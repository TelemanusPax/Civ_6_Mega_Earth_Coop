"""Clothes of the Plains (Lakota, Comanche, Kiowa), of the Tlingit and their neighbours, and of the American frontier. See GUIDE_plains.md.
o = Outfit(Body()); c = war_shirt(o, upper="#2f5a78", lower="#c9a13a"); leggings(o); breechcloth(o); breastplate(o); o.dress(f)
wear(o, "hunkpapa rifleman") dresses a whole man; every garment is one call and returns its Cloth, so that others can add trims.
Lengths and widths in cm, heights as names or units, angles in degrees (0 front, 90 left): as in garment.py."""
import functools, hashlib, inspect, json, math, os
import numpy as np
import bpy
from . import mat
from .core import *
from .skin import neighbours, spread, step
from .drape import Cloth, Shape, clip, FABRIC
from .garment import Z, lin, thicken, hull2, volume
from .mat import rgb, shade, toward
ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "art")
RNG = lambda seed=0: np.random.default_rng(abs(int(seed) * 2 + (seed < 0)))
UP = np.array([0, 0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---- Shape.near of drape.py with the same answers, about four times faster (many layers, many points)
RIMS = {}


def _rims(lim, layer):
    k = id(lim)
    if k not in RIMS or RIMS[k][0] is not lim:
        m = max(map(len, lim.values()), default=1)
        row = np.full(max(lim, default=0) + 2, -1)
        A, B = np.full((len(lim) + 1, m, 3), 1e6), np.full((len(lim) + 1, m, 3), 1e6)
        for i, (f, e) in enumerate(lim.items()):
            row[f] = i
            for j, (a, b) in enumerate(e):
                A[i, j], B[i, j] = a, b
        RIMS[k] = lim, row, A, B, layer.v.min(0), layer.v.max(0)
    return RIMS[k][1:]


def _near(self, P):
    P = np.asarray(P, float).reshape(-1, 3)
    C = N = D = None
    for i, (t, lim) in enumerate(self.trees):
        ix = np.arange(len(P))
        if i:                                                   # a layer farther away than what was found cannot be the outermost one
            row, A, B, lo, hi = _rims(lim, self.layers[i])
            ix = np.nonzero(np.linalg.norm(np.maximum(np.maximum(lo - P, P - hi), 0), axis=1) <= np.maximum(D, 0) + 1e-9)[0]
            if not len(ix):
                continue
        q = [t.find_nearest(p) for p in P[ix].tolist()]
        c, n = np.array([tuple(a[0]) for a in q]), np.array([tuple(a[1]) for a in q])
        d = ((P[ix] - c) * n).sum(1)
        if i:
            f = np.array([a[2] for a in q])
            r = row[np.minimum(f, len(row) - 1)]
            m = r >= 0
            if m.any():
                a, e = A[r[m]], B[r[m]] - A[r[m]]
                k = np.clip(((c[m][:, None] - a) * e).sum(2) / np.maximum((e * e).sum(2), 1e-12), 0, 1)
                on = (np.linalg.norm(c[m][:, None] - a - e * k[..., None], axis=2) < 4e-3).any(1)
                d[np.nonzero(m)[0][on]] = 1e3
            d = np.where(d < -1.3, 1e3, d)
            m = d < D[ix]
            C[ix[m]], N[ix[m]], D[ix[m]] = c[m], n[m], d[m]
        else:
            C, N, D = c, n, d
    return C, N, D


Shape.near = _near


def wave(x, seed=0, n=5, lo=.4, hi=2.6):
    """soft random waves of x, about -1..1"""
    r = RNG(seed)
    k, p, a = r.uniform(lo, hi, n), r.uniform(0, 6.28, n), r.uniform(.5, 1, n)
    return sum(a[i] * np.sin(k[i] * np.asarray(x, float) + p[i]) for i in range(n)) / a.sum() * 1.4


# ================================================================ materials of this module, by description like those of mat.py
OWN, FAB = {}, {}


def kind(fabric):
    """decorator: a material kind m_<name>(blender name, colour, **options) and the cloth it behaves like"""
    def put(fn):
        OWN[fn.__name__[2:]] = fn
        FAB[fn.__name__[2:]] = fabric
        return fn
    return put


def stuff(text, base="buckskin"):
    """makes mat.py know a description such as "buckskin #c8a878 dirt=.5" (kinds: OWN). A bare colour gets the kind in base"""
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


if not getattr(mat.make, "plains", 0):                          # every part may use the kinds of this module: o.belt("waist", 4, "buckskin #b89a6a")
    def _know(text, make=mat.make):
        return make(stuff(text))
    _know.plains = 1
    mat.make = _know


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


def know():
    for k, f in FAB.items():
        FABRIC.setdefault(k, FABRIC[f])


def cape(o, label, m, hem, fabric=None, **kw):
    """Outfit.cape for the materials of this module"""
    know()
    k = m.split()[0]
    if fabric and k not in FABRIC:
        FABRIC[k] = FABRIC[fabric]
    return o.cape(label, m, hem, **kw)


def fab(text, other="suede"):
    """the cloth of the simulation for a material text"""
    k = text.split()[0]
    return FAB.get(k) or (k if k in FABRIC else other)


def image(name, a, soft=True):
    """numpy picture (rows from the bottom, columns, 1-4) -> Blender image, kept inside the file"""
    old = bpy.data.images.get(name)
    if old:
        return old
    a = np.asarray(a, np.float32)
    a = a[..., None] if a.ndim == 2 else a
    h, w, k = a.shape
    q = np.ones((h, w, 4), np.float32)
    q[..., :max(3, k)] = a if k != 1 else np.repeat(a, 3, 2)
    im = bpy.data.images.new(name, w, h, alpha=k == 4)
    im.pixels.foreach_set(np.clip(q, 0, 1).ravel())
    im.pack()
    return im


def tex(n, im, vec, raw=False, ext="REPEAT", near=False):
    """-> colour, alpha of an image at vec"""
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension, t.interpolation = im, ext, "Closest" if near else "Linear"
    if raw:
        im.colorspace_settings.name = "Non-Color"
    n.t.links.new(vec, t.inputs[0])
    return t.outputs[0], t.outputs[1]


def xyz(n, v):
    s = n.t.nodes.new("ShaderNodeSeparateXYZ")
    n.t.links.new(v, s.inputs[0])
    return s.outputs


def vec(n, x, y, z=0.0):
    return n.put("ShaderNodeCombineXYZ", X=x, Y=y, Z=z)


def mul(n, a, b):
    return n.math("MULTIPLY", a, b)


def ridges(n, scale, width=.06, seed=0, detail=3, dist=.6, vec=None):
    """thin crease lines: 1 on the line"""
    return n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(scale, detail, .55, vec=vec, dist=dist, seed=seed), .5)), 0, width, 1, 0)


def common(n, col, c, wear, dirt, seed, tone="#4a3a28", low=.45):
    """rubbed edges, dark hollows, dirt"""
    if wear:
        col = n.mix(mul(n, n.ramp(n.attr("edge", "Fac"), .02, .5), wear), col, toward(shade(c, 1.4), (.55, .48, .38), .3))
    col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .04, .6), low), col, shade(c, .42))
    return mat.grime(n, col, dirt, seed, tone)


def earth(n, col, paint, seed=0):
    """earth paint rubbed into hide between two heights: "#colour:low:high,..." (units), with uneven borders"""
    z = n.math("ADD", xyz(n, n.attr("rest"))[2], mul(n, n.math("SUBTRACT", n.noise(1.6, 4, .6, seed=seed + 9), .5), .55))
    worn = n.ramp(n.noise(5.5, 6, .72, seed=seed + 4), .26, .50, .45, .93)
    for p in paint.split(","):
        k, a, b = (p.split(":") + ["-9", "99"])[:3]
        m = mul(n, n.ramp(z, float(a) - .10, float(a) + .10), n.ramp(z, float(b) - .10, float(b) + .10, 1, 0))
        k = rgb(k)
        col = n.mix(mul(n, m, worn), col, n.mix(n.noise(3.1, 4, .6, seed=seed), shade(k, .72), shade(k, 1.18)))
    return col


@kind("suede")
def m_buckskin(name, c="#c9ab7c", wear=.35, dirt=.35, seed=0, paint=None, crease=1.0, nap=1.0, stain=.5, rough=.93, grease=.25, art=None, worn=.75, swap=None, **kw):
    """brain-tanned and smoked deer hide. paint=#colour:low:high,... (earth paint between heights), stain: smoke and handling, crease: wrinkles, grease: shine where it is worn"""
    n = mat.Net(name)
    c = rgb(c)
    big, mid, fine = n.noise(.5, 5, .62, seed=seed), n.noise(2.3, 6, .66, dist=.6, seed=seed + 1), n.noise(15, 4, .7, seed=seed + 2)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .80), shade(c, 1.10))
    if paint:
        col = earth(n, col, paint, seed)
    if art:
        col = artwork(n, col, art, seed, worn, swap=swap)
    dark = (c[0] * .50, c[1] * .40, c[2] * .30)
    col = n.mix(mul(n, n.ramp(mid, .50, .80), stain * .62), col, dark)
    col = n.mix(mul(n, n.ramp(fine, .45, .8), .26), col, shade(c, .62))
    r1 = ridges(n, 1.5, .035, seed + 5)
    r2 = ridges(n, 3.9, .05, seed + 6)
    col = n.mix(mul(n, r1, .20 * crease), col, dark)
    col = common(n, col, c, wear, dirt, seed)
    nm = n.bump(n.noise(80, 3, .75, seed=seed), .30 * nap, .012)
    nm = n.bump(n.math("ADD", n.noise(2.0, 5, .6, dist=.5, seed=seed + 7), n.math("ADD", mul(n, r1, -.22), mul(n, r2, -.10))), .50 * crease, .11, nm)
    ro = n.math("SUBTRACT", rough, mul(n, n.ramp(mid, .5, .75), grease), clamp=True)
    return n.finish(col, ro, 0, nm, Sheen_Weight=.22 * nap, Sheen_Roughness=.5, Sheen_Tint=toward(shade(c, 1.5), (.9, .85, .75), .4), Specular_IOR_Level=.22)


@kind("hide")
def m_moose(name, c="#a98358", **kw):
    """thick hide of moose, elk or sea lion, smoked brown"""
    return m_buckskin(name, c, **{**dict(crease=1.35, stain=.7, nap=.7, grease=.4), **kw})


@kind("leather")
def m_rawhide(name, c="#d5bd8a", wear=.3, dirt=.3, seed=0, **kw):
    """stiff untanned hide, a little translucent, with scraped veins"""
    n = mat.Net(name)
    c = rgb(c)
    a, v = n.noise(.9, 6, .65, seed=seed), ridges(n, 2.2, .03, seed + 2, 5, 1.4)
    col = n.mix(n.ramp(a, .3, .7), shade(c, .7), shade(c, 1.12))
    col = n.mix(mul(n, v, .35), col, (c[0] * .5, c[1] * .36, c[2] * .25))
    col = common(n, col, c, wear, dirt, seed)
    nm = n.bump(n.math("ADD", a, mul(n, v, .15)), .4, .08)
    return n.finish(col, .52, 0, nm, Specular_IOR_Level=.45, Subsurface_Weight=.12, Subsurface_Scale=.05)


@kind("wool")
def m_strand(name, c="#4a3424", rough=.60, sheen=.35, tip=None, vary=.22, **kw):
    """hair, fur, yarn and thongs made as single strands: uv u = across, v = along 0-1; tip: other colour towards the ends"""
    n = mat.Net(name)
    c = rgb(c)
    a = n.noise(1.4, 4, .6)
    col = n.mix(n.ramp(a, .3, .7), shade(c, 1 - vary), shade(c, 1 + vary))
    if tip:
        v = xyz(n, n.uv(1.0))[1]
        col = n.mix(n.ramp(v, .45, .95), col, rgb(tip))
    return n.finish(col, rough, 0, None, Sheen_Weight=sheen * .5, Sheen_Roughness=.4, Specular_IOR_Level=.35)


@kind("felt")
def m_pelt(name, c="#3a281c", seed=0, dirt=.1, lie=1.0, **kw):
    """the ground below fur: short streaky hair"""
    n = mat.Net(name)
    c = rgb(c)
    v = n.rest((9, 9, 1.6 / lie), seed)
    s, b = n.noise(1.5, 5, .7, vec=v, dist=.8), n.noise(1.1, 4, .6, seed=seed)
    col = n.mix(n.ramp(s, .3, .7), shade(c, .38), shade(c, 1.15))
    col = n.mix(mul(n, n.ramp(b, .4, .7), .5), col, shade(c, .55))
    col = common(n, col, c, .1, dirt, seed)
    return n.finish(col, .8, 0, n.bump(s, .9, .07), Sheen_Weight=.35, Sheen_Roughness=.4, Specular_IOR_Level=.3)


@kind("wool")
def m_stroud(name, c="#8c1d1f", seed=0, dirt=.25, wear=.25, **kw):
    """trade cloth: heavy fulled wool with a short nap"""
    return mat.cloth(name, rgb(c), "wool", wear=wear, dirt=dirt, seed=seed)


# ================================================================ strands: fringes, locks, fur
def off(shape, P, gap):
    """moves points that lie less than gap outside of everything worn out to that distance (quicker than Shape.out)"""
    t = shape.tree if hasattr(shape, "tree") else shape
    P = np.array(P, float)
    for i, p in enumerate(P):
        c, n, _, d = t.find_nearest(p)
        if c is not None:
            h = (p - np.array(c)) @ np.array(n)
            if h < gap and d < 1.5:
                P[i] = p + np.array(n) * (gap - h)
    return P


def strands(P, D, L, N=None, w=.30, t=.10, seg=5, sides=3, fall=.7, shape=None, gap=.10, curl=0.0, freq=1.2, turn=.6, W=None, mt="strand #c9ab7c", seed=0, taper=.5, tint=.16, root=.88, tip=1.05, down=(0, 0, -1), hug=1, cards=False):
    """many thongs, hairs or threads at once -> Part. P roots (n,3), D first directions, L lengths (cm), N the side that faces out; w, t: width and thickness (cm); sides 1 = flat ribbon, 3-4 = solid;
    fall 0..1: how soon they hang down; shape: kept outside of it by gap (cm); W: weights of the roots {bone: (n,)}; tint: difference from strand to strand; root, tip: brightness at both ends"""
    rng = RNG(seed)
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if not n:
        return Part(np.zeros((0, 3)), lv=[], fs=[0])
    D = unit(np.broadcast_to(np.asarray(D, float), (n, 3)) + 0)
    L = np.broadcast_to(np.asarray(L, float), (n,)) * CM
    N = unit(np.cross(D, (0, 1, 0)) + 1e-6) if N is None else unit(np.broadcast_to(np.asarray(N, float), (n, 3)))
    G = np.broadcast_to(np.asarray(down, float), (n, 3))
    Q = np.zeros((n, seg + 1, 3))
    Q[:, 0] = P
    d = D.copy()
    for k in range(1, seg + 1):
        f = 1 - (1 - min(fall, .995)) ** (k / seg * 3)
        d = unit(D * (1 - f) + G * f + (d - D) * .0)
        q = Q[:, k - 1] + d * (L / seg)[:, None]
        if shape is not None:
            q = off(shape, q, gap * CM)
            q = Q[:, k - 1] + unit(q - Q[:, k - 1]) * (L / seg)[:, None]
            q = off(shape, q, gap * CM * .7) if hug > 1 else q
        Q[:, k] = q
    s = np.linspace(0, 1, seg + 1)
    if curl:
        a, b = unit(np.cross(D, N) + 1e-6), N
        ph, fr = rng.uniform(0, 6.28, (n, 1)), freq * rng.uniform(.6, 1.4, (n, 1))
        u, v = np.sin(ph + 6.28 * fr * s) - np.sin(ph), np.cos(ph + 6.28 * fr * s) - np.cos(ph)
        Q = Q + (curl * L)[:, None, None] * s[None, :, None] ** .5 * (a[:, None] * u[..., None] + b[:, None] * (v * .6)[..., None])
    T = unit(np.gradient(Q, axis=1))
    M = unit(N + rng.normal(0, turn, (n, 3)))
    S = unit(np.cross(T, M[:, None]) + 1e-7)
    U = np.cross(S, T)
    wd = np.broadcast_to(np.asarray(w, float), (n,)) * CM / 2
    tp = 1 - (1 - taper) * s ** 1.6
    if sides == 1:
        o = np.array([[-1, 0], [1, 0.]])
    else:
        a = np.arange(sides) * 2 * np.pi / sides + (np.pi / 2 if sides == 3 else np.pi / 4)
        o = np.stack([np.cos(a), np.sin(a)], 1) * (1.1, 1.0)
    X = S[:, :, None] * (o[None, None, :, :1] * (wd[:, None] * tp[None])[..., None, None]) + U[:, :, None] * (o[None, None, :, 1:] * (t * CM / 2 * tp)[None, :, None, None])
    V = (Q[:, :, None] + X).reshape(-1, 3)
    m = len(o)
    j = np.arange(m if sides > 1 else 1)
    i0 = (np.arange(n)[:, None, None] * (seg + 1) + np.arange(seg)[None, :, None]) * m
    F = np.stack([i0 + j, i0 + (j + 1) % m, i0 + (j + 1) % m + m, i0 + j + m], -1).reshape(-1, 4)
    k = np.arange(seg)
    uv = np.stack(np.broadcast_arrays(np.array([0, .1, .1, 0])[None, None], np.stack([s[k], s[k], s[k + 1], s[k + 1]], 1)[:, None]), -1)
    uv = np.broadcast_to(uv, (n, seg, len(j), 4, 2)).copy()
    if cards:                                                   # one of four tufts of hairtile()
        uv[..., 0] = (uv[..., 0] * 9.9 + .05 + rng.integers(0, 4, n)[:, None, None, None]) / 4
    p = Part(V, F, uv=uv.reshape(-1, 2), mat=stuff(mt))
    b = rng.normal(1, tint, (n, 1)).clip(1 - 2 * tint, 1 + 2 * tint) * (root + (tip - root) * s[None])
    p.at["tint"] = np.repeat(np.repeat(b.reshape(-1), m)[:, None], 3, 1) - 1
    if W is not None:
        p.w = {b_: np.repeat(np.asarray(x), (seg + 1) * m) for b_, x in W.items()}
    return p


def ribbons(C, N, w, mt, W=None, rng=None, taper=.3, tint=.25):
    """flat hairs along given lines C (n, points, 3); N: the side they show"""
    n, m = C.shape[:2]
    T = unit(np.gradient(C, axis=1))
    S = unit(np.cross(T, N[:, None]) + 1e-7) * (w * CM / 2 * (1 - (1 - taper) * np.linspace(0, 1, m) ** 1.6))[None, :, None]
    V = np.stack([C - S, C + S], 2).reshape(-1, 3)
    i = (np.arange(n)[:, None] * m + np.arange(m - 1)[None]).reshape(-1, 1) * 2
    x = np.linspace(0, 1, m)
    uv = np.tile(np.stack([np.stack([0 * x[1:], x[:-1]], 1), np.stack([0 * x[1:] + .1, x[:-1]], 1), np.stack([0 * x[1:] + .1, x[1:]], 1), np.stack([0 * x[1:], x[1:]], 1)], 1).reshape(-1, 2), (n, 1))
    p = Part(V, i + np.array([[0, 1, 3, 2]]), uv=uv, mat=stuff(mt))
    b = (rng or RNG(0)).normal(1, tint, n).clip(.4, 1.6)
    p.at["tint"] = np.repeat(np.repeat(b, m * 2)[:, None], 3, 1) - 1
    if W is not None:
        p.w = {b_: np.repeat(np.asarray(y), m * 2) for b_, y in W.items()}
    return p


def even(B, gap):
    """points along a line at a distance of gap cm"""
    B = np.asarray(B, float)
    L = np.linalg.norm(np.diff(B, axis=0), axis=1).sum()
    return path(B, max(3, int(L / (gap * CM))))


def fringe(o, c, B, length=12, mt="strand #c2a273", gap=.55, w=.42, t=.13, out=.25, fall=.72, jitter=.10, vary=.14, seg=6, lean=(0, 0, 0), seed=0, label=None, sides=3, twist=0.0, bald=0.0, lift=.02, ends=None, on=None, **kw):
    """cut fringe or a row of cords hanging from a line of places B on the shell of c (see edges(), over(), limb_line()). gap: distance between two (cm), out: how far they start outwards,
    lean: extra direction, ends: lengths along the line as shares, twist > 0: twisted cords, bald: share that is missing; on = (points, normals, weights): free points instead of B"""
    rng = RNG(seed + 17)
    if on is None:
        B = even(B, gap)
        if bald:
            B = B[rng.random(len(B)) > bald * (.6 + .8 * (wave(np.arange(len(B)) * .25, seed) > .2))]
        P, N = c.at(B, c.thick * .6 + lift * CM)
        W = o._from(c, P)
    else:
        P, N, W = on
    n = len(P)
    D = N * out + np.array([0, 0, -1.0]) * (1 - out * .5) + np.asarray(lean, float) + rng.normal(0, jitter, (n, 3))
    L = length * rng.uniform(1 - vary, 1 + vary * .4, n) * (1 if ends is None else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ends)), ends))
    p = strands(P, D, L, N, w=w, t=t if not twist else w, seg=seg, sides=sides if not twist else 4, fall=fall, shape=o.env, gap=w * .45, turn=.7, W=W, mt=mt, seed=seed, curl=twist * .02, freq=2.0, **{**dict(taper=.72), **kw})
    o.layer(p, label or (c.label if c else "fringe") + "_fringe", None, False, grow=False)
    return p


def edges(c, name, side=None, least=1.2):
    """the lines made by a cut (hem, cuff, front, vent0 ...) as places on the shell, longest first"""
    return [B for B, N, closed in c.edges(name, side, n=.08, base=True, least=least)]


def has(c, name):
    """does the cloth have this edge?"""
    try:
        return bool(edges(c, name))
    except (KeyError, ValueError, IndexError):
        return False


def locks(o, c, B, length=16, mt="strand #17110d rough=.45", gap=2.4, n=16, r=.42, wrap="wool #a5211f", wl=2.2, seed=0, label=None, fall=.75, out=.35, lean=(0, 0, 0), tipmat=None, curl=.02):
    """hair locks (or ermine tails, with a white mt and a dark tipmat) with a wrapped root, hanging along places B on c, every gap cm"""
    rng = RNG(seed + 5)
    B = even(B, gap)
    P, N = c.at(B, c.thick)
    D = unit(N * out + np.array([0, 0, -1.0]) + np.asarray(lean, float) + rng.normal(0, .12, (len(P), 3)))
    W = o._from(c, P)
    q = []
    k = len(P)
    if wrap:                                                    # the bound root as a short solid stick
        q.append(strands(P, D, wl * rng.uniform(.8, 1.2, k), N, w=r * 1.9, t=r * 1.9, seg=3, sides=6, fall=.4, shape=o.env, gap=.2, W=W, mt=wrap, seed=seed, taper=.9, turn=.1, root=1, tip=1))
    i = np.repeat(np.arange(k), n)
    lt = length * rng.uniform(.75, 1.08, k)
    G = strands(P + D * (wl * .55 if wrap else 0) * CM, D, lt, N, seg=6, sides=1, fall=fall, shape=o.env, gap=r * .9, curl=curl, seed=seed, mt=mt).v.reshape(k, 7, 2, 3).mean(2)      # the middle line of every lock
    T = unit(np.gradient(G, axis=1))
    S = unit(np.cross(T, N[:, None]) + 1e-6)
    U = np.cross(S, T)
    a, h = rng.uniform(0, 6.28, k * n), np.sqrt(rng.random(k * n))
    x = np.linspace(0, 1, 7)
    sp = (.55 + .55 * np.sin(np.pi * np.clip(x * 1.15, 0, 1)) * 1.0) * r * CM          # full in the middle, together at the end
    wv = np.sin(x[None] * rng.uniform(3, 7, k * n)[:, None] + rng.uniform(0, 6, k * n)[:, None]) * .10 * r * CM * x[None]
    C = G[i] + S[i] * ((h * np.cos(a))[:, None] * sp + wv)[..., None] + U[i] * ((h * np.sin(a))[:, None] * sp * .8)[..., None]
    cut = rng.uniform(.72, 1.05, k * n)
    y = np.clip(x[None] * cut[:, None], 0, 1) * 6
    j = np.minimum(y.astype(int), 5)
    f = (y - j)[..., None]
    C = np.take_along_axis(C, j[..., None], 1) * (1 - f) + np.take_along_axis(C, j[..., None] + 1, 1) * f
    q.append(ribbons(C, unit(N[i] + rng.normal(0, .7, (k * n, 3))), .22, mt, {b: x[i] for b, x in W.items()}, rng))
    if tipmat:
        q[-1].mats.append(stuff(tipmat))
        q[-1].mi = np.tile(np.arange(6) >= 4, k * n).astype(int)
    p = join(q)
    o.layer(p, label or c.label + "_locks", None, False, grow=False)
    return p


def scatter_on(p, n, rng, where=None):
    """n random places on a Part, evenly by area -> points, normals, weights, base places. where(base) > 0: density 0..1"""
    t, own = p.tris()
    tri = p.lv[t]
    A, B, C = (p.v[tri[:, k]] for k in range(3))
    a = np.linalg.norm(np.cross(B - A, C - A), axis=1)
    base = p.at.get("base", p.v)
    if where is not None:
        a = a * np.clip(where((base[tri[:, 0]] + base[tri[:, 1]] + base[tri[:, 2]]) / 3), 0, 1)
    s = np.cumsum(a)
    i = np.searchsorted(s, rng.random(n) * s[-1]).clip(0, len(tri) - 1)
    u, v = rng.random((2, n))
    m = u + v > 1
    u, v = np.where(m, 1 - u, u), np.where(m, 1 - v, v)
    w = np.stack([1 - u - v, u, v], 1)
    mixed = lambda X: sum(X[tri[i, k]] * (w[:, k:k + 1] if X.ndim > 1 else w[:, k]) for k in range(3))
    return mixed(p.v), unit(mixed(p.normals())), {b: mixed(x) for b, x in p.w.items()}, mixed(base)


def fur(o, part, length=3.0, n=6000, color="#3a281c", tip=None, lift=.5, flow=(0, 0, -1), clump=.45, curl=.06, w=1.1, seg=2, vary=.35, where=None, thick=0.0, seed=0, label="fur", whirl=.35, tint=.22, rough=.55, cards=True):
    """hair on a cloth (or any weighted Part). length: cm, number or fn(base places); flow: way it lies; clump 0..1: tufts; where(base) 0..1: density, tip: other colour at the ends; cards: tufts of many hairs (w about 1 cm), else single hairs"""
    p, t = (part.part, part.thick) if isinstance(part, Cloth) else (part, thick * CM)
    rng = RNG(seed + 3)
    P, N, W, B = scatter_on(p, n, rng, where)
    F = np.asarray(flow(B) if callable(flow) else np.broadcast_to(flow, P.shape), float)
    F = unit(F - N * (F * N).sum(1, keepdims=True) + 1e-6)
    S = np.cross(N, F)
    a = whirl * (wave(B[:, 1] * 1.7 + B[:, 2] * .9, seed) + wave(B[:, 2] * 2.3 - B[:, 0], seed + 1))
    F = F * np.cos(a)[:, None] + S * np.sin(a)[:, None]
    L = (length(B) if callable(length) else np.full(n, float(length))) * rng.uniform(1 - vary, 1 + vary, n)
    D = unit(F * (1 - lift) + N * lift + rng.normal(0, .16, (n, 3)))
    if clump:                                                   # the ends lean to those of a few leaders
        k = max(8, n // 14)
        lead = rng.integers(0, n, k)
        from mathutils.kdtree import KDTree
        tr = KDTree(k)
        for i, j in enumerate(lead):
            tr.insert(P[j], i)
        tr.balance()
        g = lead[[tr.find(q)[1] for q in P]]
        E = P + D * (L * CM)[:, None]
        E = E * (1 - clump) + (P[g] + D[g] * (L[g] * CM)[:, None] + (P - P[g]) * .25) * clump
        D = unit(E - P)
    q = strands(P + N * (t * .8), D, L, N, w=w, seg=seg, sides=1, fall=.12, curl=curl, W=W, mt="%s %s rough=%s%s" % ("card" if cards else "strand", color, rough, " tip=" + tip if tip else ""), seed=seed, taper=.8 if cards else .12, tint=tint, turn=.4, root=.5, tip=1.12, cards=cards)
    o.layer(q, label, None, False, grow=False)
    return q


# ================================================================ pictures made here: beadwork, quillwork, prints, hair cards
PAL = dict(lakota=("#e9e4d6", "#1c3f86", "#a81e25", "#d8a62c", "#2a6a4a", "#7fb0d6"), blue=("#86b4d8", "#e9e4d6", "#a81e25", "#1c3f86", "#d8a62c", "#2a6a4a"), kiowa=("#e9e4d6", "#a81e25", "#24344f", "#d8a62c", "#7fb0d6", "#2a6a4a"),
           comanche=("#e9e4d6", "#24344f", "#a81e25", "#7fb0d6", "#d8a62c", "#2a6a4a"), crow=("#8fb6d4", "#d893a0", "#e9e4d6", "#1c3f86", "#d8a62c", "#2a6a4a"), quill=("#b4401f", "#e6ddc4", "#d9a233", "#3a5a72", "#2a1c18", "#6e2a2c"),
           whitequill=("#e6ddc4", "#b4401f", "#d9a233", "#3a5a72", "#2a1c18", "#6e2a2c"), floral=("#e9e4d6", "#c03a4a", "#2f6f45", "#d8a62c", "#3a62a8", "#e08aa0"), night=("#1a1c2a", "#c03a4a", "#3f8a55", "#e0b13a", "#7fb0d6", "#e9e4d6"),
           red=("#a4242a", "#e9e4d6", "#1c3f86", "#d8a62c", "#2a6a4a", "#7fb0d6"), tlingit=("#232a45", "#e9e4d6", "#c03a4a", "#4b9a6a", "#d8a62c", "#7fb0d6"))


def screen(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def chart(style, W, H, seed=0):
    """stitches of beadwork or quillwork: H rows along the strip, W across -> number of the colour (0 = ground).
    styles: lakota (tipis tip to tip and boxes), steps, bars, cross, blocks, diagonal, bands, feather, floral, rosette, plain"""
    X, Y = np.meshgrid(np.arange(W) - (W - 1) / 2, np.arange(H) + .5)
    A, h, a = np.abs(X), W / 2, np.zeros((H, W), int)
    st = lambda v, k: np.floor(v / k) * k
    rng = RNG(seed)

    def beat(t):                                                # an even number of motifs -> distance from the middle of the motif, from its border, number
        n = max(1, int(round(H / t)))
        T = H / n
        q = (Y / T) % 1
        d = np.abs(q - .5) * T
        return d, T / 2 - d, T, (Y // T).astype(int)
    if style == "lakota":
        d, e, T, i = beat(W * 2.3)
        L = T * .31
        w = h * .92 * st(d, 2) / L
        m = d < L
        a[m & (A <= w)] = 1
        a[m & (A <= w - 3) & (d > L * .38)] = 2
        a[m & (A <= w - 6) & (d > L * .62)] = 3
        a[(d >= L) & (d < L + 2)] = 3
        a[e < T * .11] = 2
        a[e < T * .11 - 2] = 5
        a[(e < T * .11 - 2) & (A < h * .28)] = 1
        a[(e < 2) & (A < h * .62)] = 1
    elif style == "steps":
        d, e, T, i = beat(W * 1.5)
        w = h * (1 - st(d, 2) / (T * .46))
        a[(h - A) <= w * .62] = 1
        a[(h - A) <= w * .62 - 3] = 2
        a[(h - A) <= w * .62 - 6] = 3
        r = A + st(e, 2)
        a[r < h * .55] = 4
        a[r < h * .28] = 3
    elif style == "bars":
        d, e, T, i = beat(W * 1.35)
        a[d < T * .27] = 1
        a[d < T * .27 - 2] = 3
        a[(d < T * .27 - 2) & (A < h * .55)] = 2
        a[(d < T * .27 - 4) & (A < h * .25)] = 0
    elif style == "cross":
        d, e, T, i = beat(W * 1.7)
        a[(A < h * .2) & (d < h * .75) | (d < h * .2) & (A < h * .75)] = 2
        a[(A < h * .07) & (d < h * .6) | (d < h * .07) & (A < h * .6)] = 3
        a[e < 3] = 1
        a[(e < T * .15) & (A > h * .6)] = 1
    elif style == "blocks":
        a = np.array([1, 0, 2, 0])[(Y // max(W, 6)).astype(int) % 4] if W > 1 else a
    elif style == "diagonal":
        a = np.array([0, 0, 1, 1, 0, 0, 2, 3])[((X + Y + 999) // 3).astype(int) % 8]
    elif style == "bands":                                      # quilled bars across
        d, e, T, i = beat(W * 1.25)
        for lo, c in ((.13, 1), (.30, 0), (.345, 4), (.40, 2), (.455, 4), (.47, 1)):
            a[d < T * .5 * (1 - lo)] = c
        a[(d < T * .16) & (np.abs(A - h * .5) < h * .12)] = 3
    elif style == "feather":
        d, e, T, i = beat(W * .8)
        k = (Y / T) % 1
        w = h * np.where(k < .7, .35 + .65 * k / .7, 1 - (k - .7) / .3)
        a[(A < w)] = 1
        a[(A < w) & (k > .55)] = 2
        a[(A < w * .3)] = 0
    elif style == "floral":
        a = flowers(W, H, seed)
    elif style == "rosette":
        r, t = np.hypot(X, Y - H / 2) / h, (np.degrees(np.arctan2(Y - H / 2, X)) + 360) % 360
        k = (t / 45) % 1
        a[(r < .98) & (np.abs(k - .5) < .5 * (1 - (r - .30) / .5)) & (r > .28)] = 1
        a[(r < .80) & (np.abs(k - .5) < .32 * (1 - (r - .30) / .36)) & (r > .28)] = 2
        a[(r > .82) & (r < .90)] = 3
        a[r > .90] = np.array([1, 0])[(t // 12).astype(int) % 2][r > .90]
        a[r < .28] = 3
        a[r < .17] = 2
    return a


def flowers(W, H, seed=0, scale=None):
    """floral beadwork: flowers with two-coloured petals on curved stems with leaves, mirrored left and right"""
    X, Y = np.meshgrid(np.arange(W) - (W - 1) / 2, np.arange(H) + .5)
    a, s = np.zeros((H, W), int), scale or min(W / 34, 1.6)
    A = np.abs(X)
    n = max(1, int(round(H / (44 * s))))
    T = H / n
    for i in range(n):
        cy = (i + .5) * T
        y = Y - cy
        for x0, y0, r, p, c, c2 in ((0, 6 * s, 9.5 * s, 8, 1, 3), (W * .36, -9 * s, 5.5 * s, 5, 4, 3), (W * .34, 14 * s, 4.2 * s, 6, 5, 1)):
            x = A - x0
            v = y - y0
            q, t = np.hypot(x, v), np.arctan2(v, x)
            stem = np.abs(A - x0 * (1 - ((v + y0 + 18 * s) / (18 * s + y0)).clip(0, 1) ** 1.0 * 0 - 0) + 0)
            f = r * (.72 + .28 * np.cos(p * t))
            a[q < f] = c
            a[q < f * .62] = np.where(np.cos(p * t) > .1, c2, c)[q < f * .62]
            a[q < r * .26] = 3 if c != 3 else 1
        line = np.abs(A - W * .36 * np.sin(np.clip((y + 20 * s) / (24 * s), 0, 1) * 1.57)) < .9
        m = line & (y > -20 * s) & (y < 8 * s) & (a == 0)
        a[m] = 2
        for x0, y0, l, b in ((W * .17, -3 * s, 6.5 * s, 30), (W * .27, 3 * s, 5.5 * s, 65), (W * .10, -13 * s, 6 * s, 15), (W * .20, -17 * s, 5 * s, -20)):
            b = np.radians(b)
            u, v = (A - x0) * np.cos(b) + (y - y0) * np.sin(b), -(A - x0) * np.sin(b) + (y - y0) * np.cos(b)
            w = 2.6 * s * np.sqrt(np.clip(1 - (u / l) ** 2, 0, 1)) * (1 - .25 * u / l)
            leaf = np.abs(v) < w
            a[leaf & (a == 0)] = 2
            a[leaf & (np.abs(v) < .6) & (a == 2)] = 3
        a[(np.abs(y + 20 * s) + A * .6 < 4.5 * s) & (a != 0) | (np.abs(y + 20 * s) + A * .6 < 4.0 * s)] = 4
    return a


def stitched(a, pal, kind="bead", lane=8, seed=0):
    """numbers of colours -> picture and relief of beads (lane stitch) or folded quills"""
    H, W = a.shape
    rng = RNG(seed + 11)
    px, py = (4, 5) if kind == "bead" else (3, 4)
    C = np.array([screen(c) for c in pal])[np.minimum(a, len(pal) - 1)] * rng.normal(1, .07 if kind == "bead" else .10, (H, W, 1))
    if kind != "bead":                                          # a quill keeps its colour over the whole lane
        C = C * (1 + rng.normal(0, .10, (H, -(-W // lane), 1)).repeat(lane, 1)[:, :W])
    C = C.repeat(py, 0).repeat(px, 1)
    u, v = (np.arange(W * px) + .5) / px, (np.arange(H * py) + .5) / py
    U, V = np.meshgrid(u % 1 * 2 - 1, v % 1 * 2 - 1)
    L = (u / lane % 1)[None].repeat(H * py, 0)
    row = np.sin(np.pi * L) ** .5
    if kind == "bead":
        b = np.sqrt(np.clip(1 - (U / 1.02) ** 2 * .75 - (np.abs(V) / 1.0) ** 3, 0, 1))
        R = b * .55 + row * .45
        C = C * (.34 + .66 * b[..., None]) * (.62 + .38 * row[..., None]) + (b[..., None] > .93) * .10
    else:
        b = np.sqrt(np.clip(1 - V ** 2, 0, 1))
        R = b * .4 + row * .6
        C = C * (.55 + .45 * b[..., None]) * (.45 + .55 * np.clip(row * 1.6, 0, 1)[..., None])
    return np.clip(C, 0, 1), R


@functools.lru_cache(None)
def beads(style="lakota", w=7.0, l=60.0, pal="lakota", kind="bead", size=.22, lane=8, seed=0):
    """material of beadwork (kind "quill": quillwork) for a piece of w x l cm -> its name. pal: a name of PAL or colours (ground first); style: see chart()"""
    pal = PAL[pal] if isinstance(pal, str) else tuple(pal)
    k = size if kind == "bead" else size * .8
    W, H = max(3, int(round(w / k))), max(4, int(round(l / (k * .95))))
    name = "%s-%s-%s" % (kind, style, hashlib.md5(repr((w, l, pal, size, lane, seed)).encode()).hexdigest()[:10])

    def fn(nm):
        C, R = stitched(chart(style, W, H, seed), pal, kind, lane, seed)
        n = mat.Net(nm)
        v = n.uv((1 / (w * CM), 1 / (l * CM)))
        col = tex(n, image("wp_" + name, C), v)[0]
        rel = tex(n, image("wr_" + name, R), v, raw=True)[0]
        col = n.mix(mul(n, n.ramp(n.noise(1.3, 5, .65, seed=seed), .45, .8), .35), col, (.09, .06, .035))
        col = mat.grime(n, col, .25, seed)
        return n.finish(col, .30 if kind == "bead" else .48, 0, n.bump(rel, .8, .014), Specular_IOR_Level=.55, Coat_Weight=.25 if kind == "bead" else 0, Coat_Roughness=.15)
    return register(name, fn)


def tile(pat, colors, seed=0, px=96):
    """a small repeating print for calico, shirting and blankets -> picture"""
    C = [screen(c) for c in colors]
    x, y = np.meshgrid((np.arange(px) + .5) / px, (np.arange(px) + .5) / px)
    a = np.ones((px, px, 3)) * C[0]
    near = lambda p, q: np.hypot((x - p + .5) % 1 - .5, (y - q + .5) % 1 - .5)
    ang = lambda p, q: np.arctan2((y - q + .5) % 1 - .5, (x - p + .5) % 1 - .5)
    c1, c2 = C[1 % len(C)], C[2 % len(C)]
    if pat == "dots":
        for p in ((.25, .25), (.75, .75)):
            a[near(*p) < .10] = c1
    elif pat == "sprig":                                        # little flowers with two leaves
        for i, p in enumerate(((.25, .28), (.75, .78))):
            q, t = near(*p), ang(*p)
            a[q < .10 * (.75 + .3 * np.cos(5 * t))] = c1
            a[q < .035] = C[0]
            for s in (1, -1):
                r, b = near(p[0] + s * .11, p[1] - .13), ang(p[0] + s * .11, p[1] - .13)
                a[r < .075 * np.abs(np.cos(b - s * .8)) ** .7] = c2
    elif pat == "stripe":
        a[(x % .5) < .16] = c1
        a[np.abs(x % .5 - .32) < .02] = c2
    elif pat == "pin":
        a[(x % .25) < .06] = c1
    elif pat == "check":
        k = ((x % .5) < .25).astype(float) + ((y % .5) < .25)
        a = C[0] + (c1 - C[0]) * (k / 2)[..., None]
    elif pat == "plaid":
        for v in (x, y):
            for lo, hi, c, f in ((.05, .30, c1, .5), (.55, .62, c2, .6), (.68, .75, c2, .6)):
                m = (v > lo) & (v < hi)
                a[m] = a[m] * (1 - f) + c * f
    elif pat == "paisley":
        for p, s in (((.25, .3), 1), ((.75, .8), -1)):
            q, t = near(*p), ang(*p)
            f = .17 * (.62 + .38 * np.cos(t - .9 * s + q * 9))
            a[q < f] = c1
            a[q < f * .6] = c2
            a[q < f * .3] = C[0]
    return np.clip(a, 0, 1)


@kind("cotton")
def m_calico(name, c="#8a2a2c", pat="sprig", c2="#e6dcc4", c3="#2a3a5a", size=3.0, seed=0, wear=.3, dirt=.25, **kw):
    """printed cotton or shirting. pat: dots sprig stripe pin check plaid paisley; c2, c3: other colours, size: cm of the repeat"""
    n = mat.Net(name)
    k = "wt_" + hashlib.md5(repr((c, pat, c2, c3)).encode()).hexdigest()[:10]
    col = tex(n, image(k, tile(pat, (c, c2, c3))), n.uv(1 / (size * CM)))[0]
    fade = n.noise(.8, 5, .6, seed=seed)
    col = n.mix(mul(n, n.ramp(fade, .4, .75), .5 * wear + .1), col, toward(rgb(c), (.6, .56, .48), .45))
    col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .04, .5), .45), col, shade(rgb(c), .35))
    col = mat.grime(n, col, dirt, seed)
    w = n.math("ADD", n.wave(90, n.uv(1.0), "X"), n.wave(90, n.uv(1.0), "Y"))
    nm = n.bump(n.noise(6, 4, .6, seed=seed), .12, .04, n.bump(w, .10, .006))
    return n.finish(col, .86, 0, nm, Sheen_Weight=.12, Specular_IOR_Level=.25)


@kind("wool")
def m_blanket(name, c="#e4dcc6", bars="", seed=0, wear=.2, dirt=.25, nap=1.0, art=None, worn=.1, swap=None, **kw):
    """thick trade blanket. bars=#colour:low:high,... stripes between two heights on the cut (units); needs a garment made by simulation"""
    n = mat.Net(name)
    c0 = rgb(c)
    z = n.math("ADD", xyz(n, n.attr("base"))[2], mul(n, n.math("SUBTRACT", n.noise(14, 3, .6, seed=seed), .5), .05))
    col = n.mix(n.ramp(n.noise(1.2, 5, .6, seed=seed), .3, .7), shade(c0, .84), shade(c0, 1.06))
    for b in [x for x in str(bars).split(",") if x]:
        k, lo, hi = b.split(":")
        m = mul(n, n.ramp(z, float(lo) - .015, float(lo) + .015), n.ramp(z, float(hi) - .015, float(hi) + .015, 1, 0))
        k = rgb(k)
        col = n.mix(m, col, n.mix(n.noise(3, 4, .6, seed=seed), shade(k, .8), shade(k, 1.12)))
    if art:
        col = artwork(n, col, art, seed, worn, swap=swap)
    fz = n.noise(38, 4, .75, seed=seed)
    col = n.mix(mul(n, n.ramp(fz, .4, .75), .18), col, shade(c0, .55))
    col = common(n, col, c0, wear, dirt, seed)
    nm = n.bump(fz, .35 * nap, .02, n.bump(n.wave(34, n.uv(1.0), "Y", 1.2), .15, .012))
    return n.finish(col, .96, 0, nm, Sheen_Weight=.4 * nap, Sheen_Roughness=.5, Sheen_Tint=toward(c0, (1, 1, 1), .4), Specular_IOR_Level=.15)


def hairtile(seed=0, k=4, w=64, h=160, hairs=11):
    """k different tufts side by side: brightness and alpha"""
    rng = RNG(seed)
    B, Al = np.zeros((h, w * k)), np.zeros((h, w * k))
    x, v = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
    for i in range(k):
        b, al = np.zeros((h, w)), np.zeros((h, w))
        for j in rng.permutation(hairs):
            x0, l = .12 + .76 * (j + rng.uniform(0, 1)) / hairs, rng.uniform(.62, 1.0)
            c = x0 + (rng.normal(0, .10) + (.5 - x0) * .55) * v ** 1.6 + .02 * np.sin(v * rng.uniform(4, 9) + rng.uniform(0, 6))
            r = rng.uniform(.024, .046) * np.clip((l - v) / .30, 0, 1) ** .6
            m = np.clip((r - np.abs(x - c)) / .012 + .5, 0, 1) * (v < l)
            s = rng.uniform(.62, 1.25) * (1 - .35 * ((x - c) / np.maximum(r, 1e-3)).clip(-1, 1) ** 2)
            b, al = b * (1 - m) + s * m, np.maximum(al, m)
        B[:, i * w:(i + 1) * w], Al[:, i * w:(i + 1) * w] = b, al
    return B / np.maximum(Al, .2), Al


@kind("wool")
def m_card(name, c="#4a3424", rough=.55, tip=None, vary=.2, sheen=.3, **kw):
    """tufts of hair as flat cards (made by strands(cards=True)); tip: other colour towards the ends"""
    n = mat.Net(name)
    c = rgb(c)
    B, Al = hairtile()
    a = np.concatenate([np.repeat((B * .5)[..., None], 3, 2), Al[..., None]], 2)
    im = image("wp_hair", a)
    im.alpha_mode = "CHANNEL_PACKED"
    col, al = tex(n, im, n.uv(1.0), raw=True, ext="EXTEND")
    big = n.noise(1.2, 4, .6)
    base = n.mix(n.ramp(big, .3, .7), shade(c, 1 - vary), shade(c, 1 + vary))
    if tip:
        base = n.mix(n.ramp(xyz(n, n.uv(1.0))[1], .35, .9), base, rgb(tip))
    col = n.mix(1.0, base, n.mix(1.0, col, (2, 2, 2), "MULTIPLY"), "MULTIPLY")
    return n.finish(col, rough, 0, None, Alpha=al, Sheen_Weight=sheen, Sheen_Roughness=.35, Specular_IOR_Level=.3)


# ================================================================ lines and pieces on garments
def shoot(c, A, D, far=6.0):
    """first places where rays from A along D meet the shell of c; nan: nothing there"""
    t = c._tree()[0]
    h = [t.ray_cast(a, d, far)[0] for a, d in zip(np.asarray(A, float), np.asarray(D, float))]
    return np.array([q if q is not None else (np.nan,) * 3 for q in h], float)


def over(c, y, z0, z1, n=48, top=9.8):
    """line on the shell of c over the shoulder at y cm sideways (+ left): from height z0 in front to z1 at the back"""
    y = y * CM
    a = np.radians(np.linspace(0, 180, 27)[1:-1])
    f, b = np.linspace(Z(z0), top, 12), np.linspace(top, Z(z1), 12)
    A = [(6, y, z) for z in f] + [(.05 + 4 * np.cos(t), y, top + 4 * np.sin(t)) for t in a] + [(-6, y, z) for z in b]
    D = [(-1, 0, 0)] * 12 + [(-np.cos(t), 0, -np.sin(t)) for t in a] + [(1, 0, 0)] * 12
    P = shoot(c, A, D)
    P = P[np.isfinite(P[:, 0])]
    P = P[np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > .02])]
    return path(P, n)


def on_limb(o, c, t, a, side=1, limb="arm"):
    """places on a sleeve or trouser leg: share t of the way, degrees a round it (0 front, 90 outer side, 180 back)"""
    if limb == "arm":
        return o.on_arm(c, t, a, side)
    A, B, C = o.leg_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
    s = t[..., None] * (l1 + l2)
    d = np.where(s < l1, (B - A) / l1, (C - B) / l2)
    k = np.where(s < l1, A + (B - A) / l1 * s, B + (C - B) / l2 * (s - l1))
    u = unit(np.cross(d, (1.0, 0, 0)))
    u = u * np.where(u[..., 1:2] < 0, -1, 1)
    f = np.cross(u, d)
    f = f * np.where(f[..., :1] < 0, -1, 1)
    e = (f * np.cos(a)[..., None] + u * np.sin(a)[..., None]) * (1, side, 1)
    k = k * (1, side, 1)
    P = shoot(c, (k + e * .02).reshape(-1, 3), e.reshape(-1, 3), 1.9).reshape(k.shape)
    r = np.linalg.norm(P - k, axis=-1)
    bad = np.isnan(r)
    if bad.any():
        r = np.where(bad, np.nanmedian(r) if (~bad).any() else .6, r)
        P = np.where(bad[..., None], k + e * r[..., None], P)
    return P


def limb_line(o, c, t0, t1, a=90, side=1, limb="arm", n=40):
    """line along a sleeve or leg at a degrees round it (a may be a pair: start, end)"""
    return on_limb(o, c, np.linspace(t0, t1, n), np.linspace(*np.broadcast_to(np.asarray(a, float), 2), n), side, limb)


def limb_band(o, c, t0, t1, w, a=90, side=1, limb="arm", n=48, cols=6):
    """places for a strip w cm wide along a sleeve or leg (rows along it)"""
    t = np.linspace(t0, t1, n)
    ax = o.arm_axis() if limb == "arm" else o.leg_axis()
    L = on_limb(o, c, t, np.full(n, float(a)), side, limb)
    r = np.maximum(o.along(o.left(L), ax)[1], .25)
    u = np.linspace(-.5, .5, cols)
    ang = a + np.degrees(u[None] * w * CM / r[:, None])
    return on_limb(o, c, np.repeat(t[:, None], cols, 1), ang, side, limb)


def line_band(o, c, L, w, cols=6):
    """places for a strip w cm wide along a line L on the shell"""
    T, M = np.gradient(L, axis=0), o._shell_normals(c, L)
    for _ in range(3):
        M[1:-1] = M[1:-1] * .5 + (M[:-2] + M[2:]) * .25
    S = unit(np.cross(M, T))
    return L[:, None] + S[:, None] * (np.linspace(-.5, .5, cols) * w * CM)[None, :, None]


def sheet(o, c, B, mt, lift=.12, thick=.25, label=None, uv=None, swell=0.0, layer=True):
    """a piece sewn on c: B places on its shell (rows, columns, 3); uv in units, default real lengths"""
    r, k = B.shape[:2]
    up = np.sin(np.linspace(0, np.pi, r))[:, None] * np.sin(np.linspace(0, np.pi, k))[None] * swell
    P, N = c.at(B.reshape(-1, 3), c.thick + (lift + up.ravel()) * CM)
    P = P.reshape(r, k, 3)
    P[1:-1] = P[1:-1] * .6 + (P[:-2] + P[2:]) * .2
    g = grid(P, mat=stuff(mt), uv=uv)
    g = g if (g.normals() * N).sum() > 0 else g.flip()
    g.at["base"] = B.reshape(-1, 3)
    g.w = o._from(c, g.v)
    s = thicken(g, thick * CM, 0)
    if layer:
        o.layer(s, label or c.label + "_trim", None, False, grow=False)
    return s


def strip(o, c, B, style="lakota", w=7.0, pal="lakota", kind="bead", edge=None, lift=.12, thick=.3, seed=0, label=None, back="buckskin #b89a6a", **kw):
    """a strip of beadwork (kind "quill": quillwork; style = a material text: that) along a line or band B on the shell. edge: colours of a narrow border of blocks"""
    B = line_band(o, c, B, w) if B.ndim == 2 else B
    l = np.linalg.norm(np.diff(B[:, B.shape[1] // 2], axis=0), axis=1).sum() / CM
    m = style if (" " in style or "#" in style) else beads(style, float(w), round(float(l), 1), pal, kind, seed=seed, **kw)
    p = sheet(o, c, B, m, lift, thick, label or c.label + "_strips")
    if edge:
        for j, s in ((0, 1), (-1, -1)):
            E = line_band(o, c, B[:, j] + (B[:, j] - B[:, j - s if j else 1]) * .12, .9, 3)
            sheet(o, c, E, beads("blocks", .9, round(float(l), 1), edge, seed=seed), lift + .03, thick + .05, label or c.label + "_strips")
    return p


def fin(o, c, B, w=6.0, mt="buckskin #c2a273", back=(-1, 0, 0), stand=.45, wavy=.7, thick=.25, ends=None, seed=0, label=None):
    """a flap of the seam standing off along a line B (leggings, coats): w cm wide, turned to back. Returns the points of its free edge, normals, weights (for fringe(on=))"""
    P, N = c.at(B, c.thick * .5)
    n = len(P)
    e = np.asarray(back, float) - N * (N @ np.asarray(back, float))[:, None]
    e = unit(e)
    ww = np.full(n, w) if ends is None else w * np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ends)), ends)
    s = np.linspace(0, 1, 7)
    f = wave(np.arange(n) * .33, seed + 3)
    rows = []
    for x in s:
        d = N * (.5 * min(x * 6, 1) + x * w * stand * .5 + f * wavy * x)[:, None] if np.ndim(x * f) else 0
        rows.append(P + (d + e * (ww * x * .92)[:, None]) * CM)
    V = np.stack(rows, 1)
    g = grid(V, mat=stuff(mt))
    W = o._from(c, P)
    g.w = {b: np.repeat(x, len(s)) for b, x in W.items()}
    p = thicken(g, thick * CM, 0)
    o.layer(p, label or c.label + "_flap", None, False, grow=False)
    return V[:, -1], unit(N * .6 + e), W


def furedge(o, c, edge, length=3.5, color="#3a281c", tip=None, gap=.5, out=1.0, up=.35, w=1.1, label=None, seed=0, side=None):
    """a rim of hair along a cut edge of c: hem open front cuff ..."""
    rng = RNG(seed + 8)
    for B, M, closed in c.edges(edge, side, n=.05, base=True, least=.8):
        T = np.roll(B, -1, 0) - np.roll(B, 1, 0) if closed else np.gradient(B, axis=0)
        O = unit(np.cross(T, M))
        n = max(4, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / (gap * CM)))
        i = np.sort(rng.integers(0, len(B), n * 2))
        P, N = c.at(B[i] - O[i] * rng.uniform(0, 1.2, (len(i), 1)) * CM, c.thick * .7)
        D = O[i] * out + N * up * rng.uniform(-.4, 1.3, (len(i), 1)) + rng.normal(0, .16, (len(i), 3))
        q = strands(P, D, length * rng.uniform(.7, 1.1, len(i)), N, w=w, seg=3, sides=1, fall=.35, W=o._from(c, P), mt="card %s%s" % (color, " tip=" + tip if tip else ""), seed=seed, taper=.8, tint=.2, root=.55, tip=1.1, turn=.5, cards=True)
        o.layer(q, label or c.label + "_fur", None, False, grow=False)


def furroll(o, P, r=3.0, length=3.0, color="#3a281c", tip=None, n=2200, closed=False, label="fur", seed=0, flat=.75, w=1.1):
    """a roll of fur along points near the body: the turned-over edge of a robe, a fur collar, an otter wrap"""
    g = o.bundle(P, stuff("pelt " + color), r, 3, label=label, closed=closed, seed=seed, flat=flat)
    fur(o, g, length, n, color, tip, lift=.45, flow=lambda B: np.array([0, 0, -1.0]) + np.stack([B[:, 0] * .6, B[:, 1] * .4, 0 * B[:, 0]], 1), seed=seed, label=label, w=w)
    return g


def natural(o, z, tabs=13, at=1.62, width=.34, uneven=.8, seed=0, back=None):
    """hem of a hide left as it grew: middle at height z, the legs of the animal hang tabs cm lower near the sides"""
    zb = z if back is None else back

    def fn(P):
        y, s = np.abs(P[:, 1]), np.where(P[:, 0] > .25, 1.0, -1.0)
        leg = step(y, at - width * 1.5, at - width * .2) ** 1.4 * (1 - .25 * step(y, at + width * .3, at + width * 1.4))
        h = np.where(s > 0, z, zb) - tabs * CM * leg + CM * uneven * (wave(P[:, 1] * 3.3 + s * 5, seed) + .35 * wave(P[:, 1] * 11 + s, seed + 1))
        return np.where(o.is_arm(P), -1, h - P[:, 2])
    return fn


def ragged(o, sleeve, uneven=1.2, seed=0):
    """uneven end of a hide sleeve"""
    A = o.arm_axis()
    L = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])

    def fn(P):
        t, a, _ = o.limb_place(P, "arm")
        return np.where(o.is_arm(P), (t - sleeve) * L + CM * uneven * (wave(np.radians(a) * 1.5, seed) + .3 * wave(np.radians(a) * 5, seed + 1)) - CM * 2.0 * np.cos(np.radians(a - 160)), -1)
    return fn


# ================================================================ Plains: shirts, leggings, breechcloths
def hidemat(m, upper=None, lower=None, at=9.0, extra=""):
    """hide with painted upper and lower half"""
    p = ",".join(["%s:%.2f:99" % (upper, at)] * bool(upper) + ["%s:-9:%.2f" % (lower, at - .05)] * bool(lower))
    m = ("buckskin " + m) if m[0] == "#" else m
    return stuff(m + (" paint=" + p if p else "") + extra)


def bib(o, c, mt="stroud #8c1d1f", w=8.5, h=17, shape="triangle", back=False, edge="lakota", fringes=None, seed=0, lift=.15):
    """the flap below the neck of a hide shirt (front or back): shape triangle, square or round; edge: border of beads; fringes: material of a fringe along it"""
    u = np.linspace(-1, 1, 17)
    B0, M, cl = c.edges("neck", None, n=.05, base=True)[0]
    s = -1 if back else 1
    m = (B0[:, 0] - .16) * s > -.05
    zn = np.array([np.interp(abs(x), *np.sort(np.stack([np.abs(B0[m, 1]), B0[m, 2]]), axis=1)) if False else B0[m][np.abs(B0[m][:, 1] - x).argmin(), 2] for x in u * w * CM]) - .4 * CM
    f = dict(triangle=1 - np.abs(u), square=0 * u + 1, round=np.sqrt(np.clip(1 - u * u, 0, 1)))[shape]
    zl = np.minimum(zn[len(u) // 2] - h * CM * f, zn - 1.0 * CM)
    v = np.linspace(0, 1, 14)
    zz = zn[None] + (zl - zn)[None] * v[:, None]
    B = o.front(c, np.repeat((u * w * CM)[None], len(v), 0), zz, back)
    sheet(o, c, B[::-1], mt, lift, .3, c.label + "_bib")
    if edge:
        E = o.front(c, u * w * CM, zl + .45 * CM, back)
        E = path(E, 40)
        strip(o, c, line_band(o, c, E, 1.3, 3), "blocks", 1.3, edge, lift=lift + .3, label=c.label + "_bib", size=.26)
    if fringes:
        fringe(o, c, path(o.front(c, u * w * CM, zl, back), 50), 9, fringes, gap=.6, seed=seed, label=c.label + "_bib")


def war_shirt(o, hide="buckskin #cdb389", upper=None, lower=None, strips="lakota", pal="lakota", kind="bead", strip_w=7.0, fringes="hair", fringe_l=None, bib_="stroud #8c1d1f", bib_shape="triangle", rosette=None, hem="natural", z=5.75, tabs=11,
              sleeve=.93, ease=3.5, arm=(4.0, 5.0, 5.5), sides=8.75, hair="#17110d", art=None, frill=None, flare=5, neck=(11.2, 4.5), edge="lakota", seed=0, label="shirt", **kw):
    """hide shirt of the Plains, cut like a poncho with half-open sides and the natural edge of the skins. upper, lower: colours rubbed into both halves (chiefs' shirts: blue over yellow).
    strips: pattern of the bands over shoulders and arms (chart(), None: none), kind bead or quill, pal: colours; fringes: hair (locks), hide, twisted, ermine or None, along the bands; bib_: colour of the neck flap (None);
    rosette: pattern palette of a large disc on breast and back; hem natural, straight or fringed; sides: height where the open sides begin (None: sewn); art: painting from ART (see painted()); frill: length of a cut fringe at hem and cuffs"""
    m = hidemat(hide, upper, lower)
    if art:
        m = painted(m, art)
    zt = z - (tabs * CM if hem == "natural" else 0)
    cuts = dict(cuff=ragged(o, sleeve, seed=seed))
    if hem == "natural":
        cuts["hem"] = natural(o, z, tabs, seed=seed)
    v = [(90, sides, 4), (-90, sides, 4)] if sides else []
    c = o.top(label, m, "suede", dict(chest=ease, waist=ease + 1, hip=ease + 1), zt - .15, flare, .9, sleeve, arm, neck, vents=v, full=(1.05, 1.10, 1.08), slack=(1.01, 1.04), cuts=cuts, pins=("neck",), **{**dict(h=.15), **kw})
    if art:
        flatten(o, c)
    trims(o, c, strips, pal, kind, strip_w, fringes, fringe_l, hide, hair, edge, sleeve, seed)
    if rosette:
        for b in (False, True):
            disc(o, c, 0, 9.05 if not b else 9.35, 12.5, rosette, kind, back=b)
    if bib_ and not rosette:
        for b in (False, True):
            bib(o, c, bib_ if " " in bib_ else "stroud " + bib_, shape=bib_shape, back=b, edge=edge, fringes=("strand " + tone(hide, .95)) if fringes in ("hide", "twisted") else None, seed=seed)
    if frill or hem == "fringed":
        cutfringe(o, c, "hem", frill or 9, hide, seed)
        cutfringe(o, c, "cuff", (frill or 9) * .7, hide, seed)
    return c


def tone(m, f=1.0):
    """the colour of a material text, brighter or darker"""
    x = next((w for w in m.split() if w[0] == "#"), "#c2a273")
    return "#%02x%02x%02x" % tuple(int(255 * min(1, v * f)) for v in screen(x))


def cutfringe(o, c, edge, length=9, hide="#c2a273", seed=0, side=None, gap=.6, **kw):
    """fringe cut from the edge of a hide garment itself (hem, cuff, front, vent0 ...)"""
    for i, B in enumerate(edges(c, edge, side)):
        fringe(o, c, B, length, "strand " + tone(hide, .96), gap=gap, w=.5, out=.12, seed=seed + i, **kw)


def trims(o, c, strips="lakota", pal="lakota", kind="bead", w=7.0, fringes="hair", length=None, hide="#c2a273", hair="#17110d", edge="lakota", sleeve=.93, seed=0, shoulder=(8.35, 8.35), y=13.5, arms=True):
    """bands over both shoulders and down the sleeves, with hair locks, fringes or ermine along them"""
    hs = "strand " + tone(hide, .97)
    for s in (1, -1):
        L = over(c, y * s, shoulder[0], shoulder[1], 60)
        if strips:
            strip(o, c, L, strips, w, pal, kind, edge, seed=seed)
        A = limb_band(o, c, .13, sleeve - .10, w, 78, s) if arms else None
        if strips and arms:
            strip(o, c, A, strips, w, pal, kind, edge, seed=seed + 1)
        if not fringes:
            continue
        E = line_band(o, c, L, w + 1.4, 3)
        a, b = E[:, 0], E[:, -1]
        a = a if np.abs(a[:, 1]).mean() > np.abs(b[:, 1]).mean() else b
        n = len(a)
        lines = [(a[: n * 2 // 5], 0), (a[n * 3 // 5:], 0)] + ([(limb_line(o, c, .13, sleeve - .06, 118, s, n=50), 1)] if arms else [])
        for i, (B, arm) in enumerate(lines):
            if fringes in ("hair", "ermine", "horse"):
                er = fringes == "ermine"
                l = length or (17 if er else 21)
                locks(o, c, B, l, ("strand #e8e2d2 rough=.6" if er else "strand %s rough=.42" % hair), gap=3.4 if er else 2.5, n=20 if er else 24, r=.55 if er else .42, wrap="stroud #a5211f" if not er else None, tipmat="strand #120e0c" if er else None, seed=seed + i, label=c.label + "_locks",
                      lean=(-.15, .12 * s, 0))
            elif fringes == "twisted":
                fringe(o, c, B, length or 24, hs, gap=.75, w=.30, twist=.8, seed=seed + i, lean=(-.12, .15 * s, 0))
            else:
                fringe(o, c, B, length or 15, hs, gap=.6, seed=seed + i, lean=(-.12, .15 * s, 0))


def disc(o, c, y, z, r, pal="quill", kind="bead", back=False, style="rosette", lift=.2, thick=.4, size=None):
    """a round piece of quillwork or beadwork, middle at y cm sideways and height z, r = radius in cm"""
    a, q = np.linspace(0, 2 * np.pi, 41), np.linspace(.02, 1, 8)
    Y, Zz = y * CM + r * CM * q[:, None] * np.cos(a), Z(z) + r * CM * q[:, None] * np.sin(a)
    B = o.front(c, Y, Zz, back)
    uv = np.stack([(q[:, None] * np.cos(a) * .5 + .5) * 2 * r * CM, (q[:, None] * np.sin(a) * .5 + .5) * 2 * r * CM], -1)
    return sheet(o, c, B, beads(style, 2.0 * r, 2.0 * r, pal, kind, size=size or max(.22, r / 34), lane=99), lift, thick, c.label + "_disc", uv)


def leggings(o, mt="buckskin #c4a676", top=(5.7, 7.2), length=1.0, ease=1.6, strip_="lakota", pal="lakota", kind="bead", strip_w=5.0, flap=5.0, fringes="hide", fringe_l=11, at=100, paint=None, ties=True, garter=None, heel=0, fabric=None, bars=None,
             full=(1.03, 1.05), seed=0, label="leggings", edge="lakota", low=True, **kw):
    """two separate leggings, open at the hips: top = height at the inner and outer side, ease: looseness (number or {share of the leg: cm}), strip_: beaded band beside the outer seam (at = degrees), flap: cm the seam stands off,
    fringes: hide, twisted, hair or None; heel: cm of long fringe trailing at the heel (Comanche, Kiowa); garter: material of a band below the knee; bars: colours of cross stripes painted on the lower part"""
    m = hidemat(mt) if mt[0] == "#" else stuff(mt)
    if bars:
        m = stuff(mt + " paint=" + ",".join("%s:%.2f:%.2f" % (k, a, b) for k, a, b in bars)) if isinstance(bars, (list, tuple)) else m
    fabric = fabric or fab(mt)
    A = o.leg_axis()
    e = ease if isinstance(ease, dict) else {0: ease, .3: ease + .3, .5: ease, .75: ease + .2, 1: ease + 1.0}
    s, r = o.leg_r
    G = o.limb(A, [(x, y + lin(x, list(e.items())) * CM) for x, y in zip(s, r)])
    L = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])
    zi, zo = top
    o.trunk({"waist": 1, "hip": 1}, 5)
    xf, xb = o._shell[:2]
    mid = lambda z: (np.interp(z, o.zz, xf) + np.interp(z, o.zz, xb)) / 2
    cut = dict(top=lambda P: P[:, 2] - zi - (zo - zi) * step(np.abs(P[:, 1]), .5, 1.35), inner=lambda P: .045 - np.abs(P[:, 1]),
               ends=lambda P: np.where(P[:, 2] < 5, (o.along(o.left(P), A)[0] - length) * L + (.35 * CM * 3 * wave(np.degrees(np.arctan2(P[:, 1], P[:, 0])) * .05, seed) if low else 0), -1))

    def grow(P):
        Q = o.left(P)
        t, _, ax, d = o.along(Q, A)
        R = ax + (Q - ax) * (full[0] + (full[1] - full[0]) * step(t, .3, .8))[:, None] + (np.clip(t, 0, None) * L * .03)[:, None] * d
        R[:, 1] *= np.where(P[:, 1] < 0, -1, 1)
        return R
    pin = lambda P: (np.abs(cut["top"](P)) < .16) * 1.0
    c = o.make(label, m, fabric, G, (-2.6, -2.8, .1), (2.6, 2.8, zo + .6), cut, {}, grow, pin, dict(mid=mid, leg=A, R=1.2, zc=8.0), .135, 32, None, True, 0, **kw)
    hs = "strand " + (tone(mt, .97) if mt.split()[0] in ("buckskin", "hide", "suede") or mt[0] == "#" else "#c2a273")
    for sd in (1, -1):
        if strip_:
            strip(o, c, limb_band(o, c, .06, length - .03, strip_w, at - 22 - strip_w * 2.0, sd, "leg", 60, 5), strip_, strip_w, pal, kind, edge, seed=seed + 3)
        S = limb_line(o, c, .02, length - .02, at, sd, "leg", 64)
        on = None
        if flap:
            on = fin(o, c, S, flap, m if fabric != "suede" else mt if mt[0] != "#" else "buckskin " + mt, back=(-1, .25 * sd, 0), seed=seed + sd, ends=(.5, 1, 1, 1, .8, 1.15))
        if fringes:
            if on:
                i = np.linspace(0, len(S) - 1, int(L * length / (.65 * CM))).astype(int)
                f = np.linspace(0, len(S) - 1, len(i))
                g = lambda X: np.stack([np.interp(f, np.arange(len(S)), X[:, k]) for k in range(X.shape[1])], 1)
                on = (g(on[0]), unit(g(on[1])), {b: np.interp(f, np.arange(len(S)), x) for b, x in on[2].items()})
            tw = fringes == "twisted"
            if fringes == "hair":
                locks(o, c, S, fringe_l, "strand #17110d rough=.45", gap=3.0, n=20, wrap="stroud #a5211f", seed=seed, lean=(-.3, .1 * sd, 0), label=label + "_locks")
            else:
                fringe(o, c, S, fringe_l, hs, gap=.65, w=.32 if tw else .42, twist=.8 if tw else 0, seed=seed + sd, lean=(-.25, .12 * sd, 0), on=on, out=.3, label=label + "_fringe")
        if heel:
            H = limb_line(o, c, length - .10, length - .01, 172, sd, "leg", 12)
            fringe(o, c, H, heel, hs, gap=.22, w=.34, twist=.6, seed=seed + 9, out=.5, lean=(-.7, 0, 0), fall=.6, seg=9, label=label + "_fringe")
        if ties:
            t = on_limb(o, c, np.array([.0]), np.array([86.0]), sd, "leg")[0]
            q = o.spot(84 * sd, Z("waist"))[0].reshape(-1, 3)[0]
            p, _ = c.at([t + (0, 0, .3)], c.thick)
            o.lay([p[0], (p[0] + q) / 2, q], 1.1, "buckskin %s" % tone(mt if "stroud" not in mt else "#b8986a", .8), .2, label=label + "_ties")
        if garter:
            o.band("LLeg" if sd > 0 else "RLeg", .60, 2.6, stuff(garter), label=label + "_garters")
    return c


def breechcloth(o, mt="stroud #8c1d1f", front=56, back=58, w=(30, 33), z=8.0, ribbon=("silk #d8b23c", "silk #23407c"), edge="lakota", fringes=0, selvedge=None, ease=1.0, label="breechcloth", seed=0, belt="leather #3a2416", **kw):
    """long cloth or hide between the legs, hanging over the belt in front and behind. front, back: length below the belt (cm); w: widths; ribbon: colours of ribbons sewn along the hem; edge: palette of a beaded border (None);
    fringes: cm of fringe at the lower edge; selvedge: colour of the undyed edge of trade cloth"""
    o.trunk({"waist": 1, "hip": 1}, 5)
    zz = Z(z)
    zf, zb = zz - front * CM, zz - back * CM
    mid = lambda P: np.interp(P[:, 2], o.zz, (o._shell[0] + o._shell[1]) / 2)
    sh = o._shell[0].copy(), o._shell[1].copy()
    ismid = lambda P: P[:, 0] > np.interp(P[:, 2], o.zz, (sh[0] + sh[1]) / 2)
    hz = lambda P: np.where(ismid(P), zf, zb) + .5 * CM * wave(P[:, 1] * 2.2, seed)
    cuts = dict(hem=lambda P: hz(P) - P[:, 2], side=lambda P: np.abs(P[:, 1]) - np.where(ismid(P), w[0], w[1]) * CM / 2 * (1 + .06 * np.clip(zz - P[:, 2], 0, 4)))
    ar = []
    if selvedge:
        ar.append((lambda P: P[:, 2] - hz(P) - 2.2 * CM, stuff("stroud " + selvedge)))
    f = fab(mt, "wool")
    c = o.skirt(label, hidemat(mt) if mt[0] == "#" else stuff(mt), f, z, min(zf, zb) - .1, ease, 3.0, (1.02, 1.10), cuts=cuts, areas=ar, cover=False, **{**dict(h=.14), **kw})
    if ribbon:
        for i, r in enumerate(ribbon):
            o.trim(c, "hem", r, 2.0, inset=(2.8 if selvedge else 1.0) + i * 2.3, thick=.1)
        o.trim(c, "side", ribbon[0], 1.4, inset=.8, thick=.1)
    if edge:
        o.trim(c, "hem", beads("blocks", 1.0, 24.0, edge), .9, inset=.05, thick=.25, fold=False)
        o.trim(c, "side", beads("blocks", 1.0, 24.0, edge), .9, inset=.05, thick=.25, fold=False)
    if fringes:
        cutfringe(o, c, "hem", fringes, "#c2a273" if mt.split()[0] not in ("buckskin", "suede", "hide") else mt, seed)
    if belt:
        o.belt(z - .02 if not isinstance(z, str) else z, 3.6, belt)
    return c


# ================================================================ painting on hide and cloth, pictures of tools/u3d/art
def flatten(o, c, mode="front", side=None, top=10.9):
    """stores where each point of a garment lies on a flat picture (attribute 'flat', cm): front = seen from the front and from behind (y left, z up, 1 or -1); robe = spread out round the back: -1..1 from edge to edge, cm down from the top"""
    for l in o.layers:
        if l["cloth"] is c:
            B = l["part"].at["base"]
            m = c.axes["mid"](B[:, 2])
            if mode == "front":
                x = np.where(o.is_arm(B), B[:, 0] - np.interp(B[:, 2], [6.9, 8.8, 10.6], [.3, -.25, .03]), B[:, 0] - m)
                q = np.stack([B[:, 1] / CM, B[:, 2] / CM, np.clip(x * 6, -1, 1)], 1)
            else:
                a = (np.degrees(np.arctan2(B[:, 1], B[:, 0] - np.where(B[:, 2] > 9.5, .1, m))) % 360) - 180
                q = np.stack([a / (180 - (side or 100)), (top - B[:, 2]) / CM, 0 * a + 1], 1)
            l["part"].at["flat"] = q
            c.part.at["flat"] = np.zeros((len(c.part.v), 3))
    return c


SHIRTS = ("ghost", "ghostcloth", "tunic", "crest")               # seen flat from the front; all others are robes
ART_NAMES = SHIRTS + ("chilkat", "crest_eagle", "crest_whale", "robe_sun", "robe_deeds", "robe_box")


def artwork(n, col, art, seed=0, worn=.75, back=None, swap=None):
    """lays a picture of tools/u3d/art (plains_<art>.png) over the colour, by the attribute 'flat' (see flatten())"""
    x, y, z = xyz(n, n.attr("flat"))
    ld = lambda f: bpy.data.images.load(os.path.join(ART, "plains_%s.png" % f), check_existing=True)
    if art in SHIRTS:
        u, v = n.math("DIVIDE", x, 130.0), n.math("DIVIDE", n.math("SUBTRACT", y, 60.0), 95.0)
        c, al = tex(n, ld(art + "_front"), vec(n, n.math("ADD", u, .5), v), ext="CLIP")
        if back is not False:
            f = art + ("_back" if os.path.exists(os.path.join(ART, "plains_%s_back.png" % art)) else "_front")
            c2, a2 = tex(n, ld(f), vec(n, n.math("SUBTRACT", .5, u), v), ext="CLIP")
            k = n.ramp(z, -.2, .2)
            c, al = n.mix(k, c2, c), n.math("ADD", mul(n, al, k), mul(n, a2, n.math("SUBTRACT", 1.0, k)))
    else:
        c, al = tex(n, ld(art), vec(n, n.math("ADD", mul(n, x, .5), .5), n.math("SUBTRACT", 1.0, n.math("DIVIDE", y, 115.0))), ext="EXTEND")
    if swap:                                                    # other colours: "#old>#new;..."
        for p in swap.split(";"):
            o_, w_ = p.split(">")
            d = n.put("ShaderNodeVectorMath", {"operation": "DISTANCE"}, 1, i0=c, i1=rgb(o_))
            c = n.mix(n.ramp(d, .05, .16, 1, 0), c, rgb(w_))
    if worn:
        w = n.ramp(n.noise(5.5, 6, .72, seed=seed + 4), .26, .52, 1 - worn * .75, 1)
        al = mul(n, al, w)
        c = n.mix(mul(n, n.ramp(n.noise(2.7, 5, .6, seed=seed), .4, .8), .35), c, n.mix(1.0, c, (.55, .5, .45), "MULTIPLY"))
    return n.mix(al, col, c)


def painted(m, art, worn=.75, swap=None):
    """adds a painting (ART_NAMES) to the material text of a hide, muslin or blanket; the garment needs flatten() after it is made"""
    return stuff(m + " art=%s worn=%s" % (art, worn) + (" swap=" + swap if swap else ""))


@kind("cotton")
def m_muslin(name, c="#ded5bd", seed=0, wear=.3, dirt=.35, art=None, worn=.6, swap=None, **kw):
    """plain cotton or canvas, may be painted (ghost shirts)"""
    n = mat.Net(name)
    c0 = rgb(c)
    col = n.mix(n.ramp(n.noise(.7, 5, .62, seed=seed), .3, .7), shade(c0, .82), shade(c0, 1.08))
    if art:
        col = artwork(n, col, art, seed, worn, swap=swap)
    col = n.mix(mul(n, n.ramp(n.noise(2.6, 6, .66, dist=.6, seed=seed + 1), .52, .8), .35), col, shade(c0, .45))
    col = common(n, col, c0, wear, dirt, seed)
    w = n.math("ADD", n.wave(80, n.uv(1.0), "X"), n.wave(80, n.uv(1.0), "Y"))
    nm = n.bump(n.noise(5, 5, .6, dist=.5, seed=seed), .22, .05, n.bump(w, .14, .006))
    return n.finish(col, .9, 0, nm, Sheen_Weight=.1, Specular_IOR_Level=.2)


@kind("wool")
def m_twined(name, c="#e2d9c0", art="chilkat", seed=0, dirt=.2, worn=.15, swap=None, **kw):
    """Chilkat weaving: mountain-goat wool twined on cedar bark, with a picture; needs flatten()"""
    n = mat.Net(name)
    c0 = rgb(c)
    col = n.mix(n.ramp(n.noise(1.1, 5, .6, seed=seed), .3, .7), shade(c0, .86), shade(c0, 1.05))
    if art:
        col = artwork(n, col, art, seed, worn, swap=swap)
    x, y, z = xyz(n, n.attr("flat"))
    v = vec(n, mul(n, x, 60.0 if art not in SHIRTS else 1.0), y)
    row = n.wave(1.9, v, "Y", .6)
    cord = n.wave(1.5, v, "X", .4)
    col = n.mix(mul(n, n.ramp(row, .75, 1.0), .30), col, n.mix(1.0, col, (.35, .32, .28), "MULTIPLY"))
    col = common(n, col, c0, .15, dirt, seed)
    nm = n.bump(n.math("ADD", mul(n, row, -.7), mul(n, cord, .5)), .55, .018)
    return n.finish(col, .95, 0, nm, Sheen_Weight=.35, Sheen_Roughness=.5, Specular_IOR_Level=.15)


# ================================================================ things worn round the neck, on the breast, arms and back
def falls(o, Y, H, back=False, sag=.03):
    """front (or back) of a thing hanging straight down from the neck or shoulders: Y sideways, H heights (rows from top to bottom) -> points on or before the clothes"""
    s = -1 if back else 1
    t = o.core.tree
    Y, H = np.broadcast_arrays(np.asarray(Y, float), np.asarray(H, float))
    X = np.array([(lambda h: h[0][0] * s if h[0] is not None else np.nan)(t.ray_cast((6 * s, a, b), (-s, 0, 0))) for a, b in zip(Y.ravel(), H.ravel())]).reshape(Y.shape)
    X = np.where(np.isnan(X) | (X < -.6), np.nanmedian(X), X)
    for i in range(1, len(X)):
        X[i] = np.maximum(X[i], X[i - 1] - sag)
    return np.stack([X * s, Y, H], -1)


def loop(z=9.6, w=.85, x=1.4):
    """points of a necklace lying round the neck and hanging down to height z in front (for o.beads, o.cord, o.lay, o.bundle)"""
    u = np.linspace(-1, 1, 13)
    f = [(x * (1 - .55 * abs(a) ** 2), w * np.sin(a * 1.45), Z(z) + (10.62 - Z(z)) * abs(a) ** 2.1) for a in u]
    return f + [(-.05, w * .98, 10.86), (-.36, w * .5, 11.02), (-.44, 0, 11.06), (-.36, -w * .5, 11.02), (-.05, -w * .98, 10.86)][::1]


def hold(o, p, at, label, smooth=0):
    """gives a loose part the weights of the clothes at one place (stays stiff) and puts it on"""
    q = o.weights(p, at=np.asarray(at, float).reshape(-1, 3) + RNG(1).normal(0, .12, (14, 3)), rigid=True)
    o.layer(q, label, None, False, grow=False)
    return q


def pipe(L=10.0, r=.42, mt="bone #e6dabd"):
    """a hair pipe (long bone bead) along x, middle at the origin, cm"""
    h = L / 2
    return lathe([(r * .30, -h), (r * .62, -h), (r * .74, -h * .93), (r, -h * .3), (r, h * .3), (r * .74, h * .93), (r * .62, h), (r * .30, h)], 9, mt, "x")


def breastplate(o, rows=34, cols=2, L=10.5, z=10.2, gap=1.0, r=.40, mt="bone #e6dabd", lace="leather #3b2618", bead="brass", mid=2, medal=None, tail=0, y=0.0, label="breastplate"):
    """hair-pipe breastplate: cols columns of bone pipes L cm long, rows one below the other from height z, leather strips between, mid rows of brass beads in the middle.
    medal: metal of a disc hung over it (peace medal), tail: cm of fringe at its lower edge"""
    gap = gap or 1.0
    zz = Z(z) - np.arange(rows) * gap * CM
    half, m = cols // 2, mid * .95 + 1.0
    if cols == 1:                                                # one column of long pipes across the breast
        ys, edge, mid = [(-L / 2, L / 2)], [L / 2 + .5], 0
    else:
        ys = [(m / 2 + k * (L + 1.0), m / 2 + k * (L + 1.0) + L) for k in range(half)]
        edge = [m / 2 - .55] + [b + .5 for _, b in ys]
    P = falls(o, np.repeat(np.linspace(-edge[-1], edge[-1], 17)[None] * CM + y * CM, rows, 0), zz[:, None])
    for _ in range(3):
        P[1:-1, :, 0] = P[1:-1, :, 0] * .5 + (P[:-2, :, 0] + P[2:, :, 0]) * .25
    x = lambda i, a: np.interp(a * CM + y * CM, P[i, :, 1], P[i, :, 0])
    lift = (r + .30) * CM
    q, rng = [], RNG(3)
    proto = pipe(L * CM, r * CM, mt)
    for i in range(rows):
        for a, b in ys:
            for s in (1, -1)[:2 if half else 1]:
                u = np.linspace(a, b, 5) * s
                X = np.array([x(i, v) for v in u])
                e = max(0, (X - np.interp(np.linspace(0, 1, 5), [0, 1], X[[0, -1]])).max())          # stays before the curve of the chest
                A, B = np.array([X[0] + e * .8 + lift, u[0] * CM + y * CM, zz[i]]), np.array([X[-1] + e * .8 + lift, u[-1] * CM + y * CM, zz[i] + rng.normal(0, .004)])
                p = proto.aim((A + B) / 2, B)
                p.at["tint"] = np.repeat(rng.normal(-.03, .06, 1), len(p.v))[:, None].repeat(3, 1) + (0, -.01, -.03)
                q.append(p)
        for k in range(mid):
            v = (k - (mid - 1) / 2) * .95
            q.append(ball(.46 * CM, bead, 10).move(x(i, v) + lift, v * CM + y * CM, zz[i]))
    for e in sorted([-e for e in edge] + edge):                  # leather between the columns
        L_ = np.array([(x(i, e) + lift, e * CM + y * CM, zz[i]) for i in range(rows)])
        L_ = np.concatenate([L_[:1] + (0, 0, gap * CM), L_, L_[-1:] - (0, 0, gap * CM)])
        q.append(sweep(L_, np.array([(-.42, -.25), (.42, -.25), (.42, .25), (-.42, .25)]) * CM * (1.0, 2.2) @ np.array([[0, 1.0], [1.0, 0]]), lace, up=(1, 0, 0)))
    p = join(q)
    at = np.stack([P[:, 8, 0], P[:, 8, 1], zz], 1)
    W = o.weights(Part(at, [(0, 1, 2)]), smooth=0).w
    k = np.clip(np.round((zz[0] - p.v[:, 2]) / (gap * CM)), 0, rows - 1).astype(int)
    p.w = {b: x_[k] for b, x_ in W.items() if b in ("Ribcage", "Spine1", "Pelvis", "Neck")}
    s_ = sum(p.w.values())
    p.w = {b: x_ / np.maximum(s_, 1e-6) for b, x_ in p.w.items()}
    o.layer(p, label, None, False, grow=False)
    for s in (1, -1):                                            # hung round the neck
        t = P[0, 8] + (lift, s * edge[-1] * .75 * CM, .4 * CM)
        o.lay([t, (.55, s * .78, 10.62), (.0, s * .72, 10.95), (-.38, s * .3, 11.05), (-.42, 0, 11.06)], 1.1, lace, .25, label=label)
    if tail:
        e = np.array([(x(rows - 1, a) + lift, a * CM + y * CM, zz[-1] - .6 * CM) for a in np.linspace(-edge[-1], edge[-1], int(edge[-1] * 2 / .8))])
        fringe(o, None, None, tail, "strand " + tone(lace, 1.3), on=(e, np.repeat([[1.0, 0, 0]], len(e), 0), {b: np.full(len(e), v[-1]) for b, v in W.items() if b in ("Ribcage", "Spine1", "Pelvis")}), label=label)
    if medal:
        peace_medal(o, medal, z=zz[rows // 2])
    return p


def disc_part(r=3.2, mt="silver", kind="medal", t=.35):
    """round metal thing in cm, back on x = 0, looking to +X: medal (raised rim and head), concho (scalloped, domed), plate (flat with rings), gorget disc"""
    if kind == "concho":
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        R = np.linspace(0, 1, 8)[1:]
        e = 1 + .045 * np.cos(a * 12)
        V = np.stack([np.stack([t + .30 * r * np.cos(min(k, .98) * 1.45) * (1 if k < .75 else .9) + .05 * np.cos(a * 12) * (k > .8), r * k * np.cos(a) * (e if k > .8 else 1), r * k * np.sin(a) * (e if k > .8 else 1)], 1) for k in R[::-1]] + [np.repeat([[t + .3 * r, 0, 0]], 48, 0)])
        p = grid(V, wrap=True, mat=mt)
        p = p if p.normals()[:, 0].sum() > 0 else p.flip()
        return p + ball(r * .2, mt, 10).scale((.6, 1, 1)).move(t + .30 * r, 0, 0)
    pr = [(r, 0), (r, t), (r * .93, t * 1.35), (r * .86, t * .95), (0, t * .85)] if kind != "plate" else [(r, 0), (r, t * .5), (r * .96, t * .7), (r * .9, t * .5), (r * .82, t * .65), (r * .74, t * .5), (r * .3, t * .8), (0, t * 1.3)]
    p = lathe(pr, 36, mt, "x")
    if kind == "medal":                                          # a head in relief, looking to the right
        h = [(-.30, -.62), (-.34, -.40), (-.16, -.30), (-.22, -.10), (-.38, .02), (-.44, .24), (-.36, .48), (-.10, .62), (.18, .56), (.32, .36), (.34, .16), (.44, .02), (.34, -.04), (.36, -.16), (.28, -.28), (.12, -.30), (.10, -.42), (.34, -.62)]
        p = p + plate([(x * r * .92, y * r * .92 + .06 * r) for x, y in h], t * .45, mt, bevel=t * .16, plane="yz").move(t * .95, 0, 0) + rivets(np.array([(t * .9, r * .72 * np.cos(a), r * .72 * np.sin(a)) for a in np.linspace(.3, 2.84, 13)]), .10 * r / 3, mt, np.array([[1.0, 0, 0]] * 13)) if True else p
    return p


def peace_medal(o, mt="silver", r=3.4, z=9.2, cord="silk #a5281f", y=0.0, kind="medal", w=.9, label="medal"):
    """silver medal on a ribbon or thong round the neck; z = height of its middle"""
    P = falls(o, np.zeros((12, 1)) + y * CM, np.linspace(10.4, Z(z), 12)[:, None])[:, 0]
    at = P[-1] + (.45 * CM, 0, 0)
    hold(o, disc_part(r, mt, kind).scale(CM).move(*at), at, label)
    top = at + (.25 * CM, 0, r * CM)
    for s in (1, -1):
        o.lay([top, (P[5][0] + .05, s * .30, P[5][2]), (.62, s * .70, 10.60), (.0, s * .72, 10.95), (-.38, s * .3, 11.05), (-.42, 0, 11.06)], w, cord, .12, label=label)
    return at


def claws(o, z=9.35, n=26, L=7.5, collar="#3f2a1a", mt="horn #b59a6a", bead="beadglass", w=.98, r=2.4, base_=None, label="claws"):
    """necklace of grizzly claws standing out from an otter-fur collar (collar=None: on a thong), a blue bead between two claws"""
    P = np.array(loop(z, w, 1.5))
    if collar:
        furroll(o, P[:13], r, 2.2, collar, None, 1500, label=label, w=.8)
        furroll(o, P[11:].tolist() + P[:2].tolist(), r * .7, 1.8, collar, None, 700, label=label, w=.8, seed=2)
    u = np.linspace(0, 1, 60)
    Q, N, T, S = o.lineup(P[:13], (r * .9 if collar else .5), shape=o.env)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]) / 1.0
    q, W, ats = [], [], []
    c = np.array([.35, 0, Z(z) + 1.05])
    for i, t in enumerate(np.linspace(.03, .97, n)):
        j = int(np.searchsorted(d / d[-1], t))
        j = min(j, len(Q) - 1)
        o_ = Q[j] - c
        o_ = o_ * (.35, 1, 1)
        out = unit(o_ - N[j] * (o_ @ N[j]))
        l = L * (1 - .28 * abs(t - .5) * 2) * RNG(i).uniform(.92, 1.05) * CM
        k = np.linspace(0, 1, 9)
        C = Q[j] + out * (k * l * .92)[:, None] + N[j] * ((np.sin(k * 2.2) * .24 - .10 * k ** 3) * l)[:, None]
        rr_ = np.array([.62, .74, .78, .74, .66, .54, .40, .24, .06]) * CM * (l / CM / 7.5)
        q.append(tube(C, rr_ * .75, 8, mt, caps=False, ry=float(rr_.max() * 1.25), up=N[j]))
        q[-1].at["tint"] = np.repeat(np.repeat(.30 - .75 * k, 8)[:, None], 3, 1)
        if i:
            q.append(ball(.52 * CM, "glass #2a5aa8" if bead == "beadglass" else bead, 9).move(*(Q[j] * .5 + last * .5 + N[j] * .3 * CM)))
        last = Q[j]
    p = o.weights(join(q), smooth=0)
    o.layer(p, label, None, False, grow=False)
    return p


def choker(o, rows=4, mt="bone #e6dabd", spacers=5, z=(11.05, 11.62), shell="shell", r=.36, lace="leather #3b2618", label="choker"):
    """close collar of rows of short hair pipes with leather spacers and a shell or metal disc at the throat"""
    a = np.radians(np.linspace(-150, 150, spacers * 2 + 1))
    q = []
    t = o.env.tree
    zs = np.linspace(z[0], z[1], rows)
    ring_ = np.zeros((rows, len(a), 3))
    for i, h in enumerate(zs):
        c = np.array([.20 + (h - 11) * .30, 0, h])
        for j, b in enumerate(a):
            d = np.array([np.cos(b), np.sin(b), 0])
            k = t.ray_cast(c + d * 1.1, -d, 1.1)
            ring_[i, j] = c + d * (min(1.1 - k[3], .78) if k[0] is not None else .56) - (0, 0, np.cos(b) * .10)
    R = np.linalg.norm(ring_[..., :2] - np.array([.25, 0]), axis=2)
    ring_[..., :2] = np.array([.25, 0]) + (ring_[..., :2] - np.array([.25, 0])) * (np.maximum(R, np.median(R, 0, keepdims=True)) / R)[..., None] * 1.06
    for i in range(rows):
        for j in range(len(a) - 1):
            A, B = ring_[i, j], ring_[i, j + 1]
            l = np.linalg.norm(B - A)
            o_ = unit((A + B) / 2 * (1, 1, 0) - (.25, 0, 0))
            q.append(pipe(l * .86, r * CM, mt).aim((A + B) / 2 + o_ * .02, B + o_ * .02))
    for j in range(len(a)):
        o_ = unit(ring_[:, j].mean(0) * (1, 1, 0) - (.25, 0, 0))
        V = ring_[:, j] + o_ * .015
        V = np.concatenate([V[:1] - (0, 0, .035), V, V[-1:] + (0, 0, .035)])
        q.append(sweep(V, np.array([(-.3, -.55), (.3, -.55), (.3, .55), (-.3, .55)]) * CM, lace, up=o_))
    p = join(q)
    k = step(p.v[:, 2], 11.0, 11.6)
    p.w = dict(Ribcage=(1 - k) * .35, Neck=.65 + .35 * k)
    o.layer(p, label, None, False, grow=False)
    if shell:
        m = len(a) // 2
        c = ring_[:, m].mean(0) + (.05, 0, -.03)
        d = disc_part(2.3, {"shell": "shell #e6dccb"}.get(shell, shell), "plate").scale(CM).rot("y", -14).move(*c)
        d.w = dict(Ribcage=np.full(len(d.v), .2), Neck=np.full(len(d.v), .8))
        o.layer(d, label, None, False, grow=False)
    return p


def necklace(o, z=9.8, r=.42, mats=("glass #2a5aa8", "glass #e6e0d0"), w=.82, strands_=1, step_=.35, label="necklace", squash=(1, 1, 1)):
    """strings of beads, one above the other"""
    for i in range(strands_):
        o.beads(loop(Z(z) + i * step_, w - i * .05), r, gap=1.08, mats=list(mats), label=label, squash=squash)


def otter(o, z=8.9, w=6.5, mt="#3a2718", discs="shell", tails=True, label="otter"):
    """breast ornament of a whole split otter skin: a fur collar with two ends hanging down in front, with shell or mirror discs"""
    P = loop(10.0, .92, 1.45)
    furroll(o, P[2:11] + P[13:], w * .42, 2.0, mt, None, 2200, closed=False, label=label, w=.8)
    for s in (1, -1):
        g = o.hang(13 * s, 10.05, (10.05 - Z(z)) / CM + 16, w, stuff("pelt " + mt), folds=1, depth=.5, grow=1.0, thick=.6, label=label, seed=s + 2, wave=.4)
        fur(o, g, 2.0, 1100, mt, label=label, w=.8, seed=s + 5)
        if discs:
            for k in range(3):
                h = 9.9 - k * .42
                p = falls(o, np.zeros((6, 1)) + s * .30, np.linspace(10.3, h, 6)[:, None])[-1, 0] + (.11, 0, 0)
                hold(o, disc_part(1.7, "shell #e6dccb" if discs == "shell" else discs, "plate").scale(CM).move(*p), p, label)


def armbands(o, t=.24, w=4.2, mt="silver", fringes=None, trailing=None, sides=(1, -1), label="armbands", style=None, pal="quill"):
    """bands on the upper arms: metal, or beads and quills (style + pal), with a hanging fringe or ribbons"""
    for s in sides:
        m = beads(style, w, 34.0, pal, "quill" if "quill" in str(pal) else "bead") if style else mt
        p, P, N = o.band("LArm" if s > 0 else "RArm", t, w, m, thick=.25, label=label)
        if fringes or trailing:
            out = P[:, 1] * s > np.median(P[:, 1] * s) - .1
            i = np.nonzero(out)[0]
            W = o._from_skin(P[i]) if hasattr(o, "_from_skin") else {k: np.asarray(x) for k, x in o.weights(Part(P[i], [(0, 1, 2)]), smooth=0).w.items()}
            fringe(o, None, None, fringes or trailing, "strand #c2a273" if fringes else "strand #a5281f", w=.42 if fringes else 1.4, on=(P[i], N[i], W), label=label)


def hung_bag(o, a, z, w, h, mat, panel=None, fringes=14, colors=("#a5281f", "#d8a62c", "#2a6a4a"), trim_="wool #a5281f", puff=1.6, twist=.6, label="bag"):
    """soft bag lying against the clothes at angle a and height z (its middle), w x h cm; panel: (share of the height, material) sewn on its lower part; fringes: cm, in the colours"""
    n, m = 12, 9
    c, no = o.spot(a, z)
    c, out = np.array(c), unit(np.array(no) * (1, 1, 0))
    sd = np.cross((0, 0, 1.0), out)
    u, v = np.linspace(-.5, .5, m), np.linspace(.5, -.5, n)
    B = np.zeros((n, m, 3))
    for i in range(n):
        for j in range(m):
            q = c + sd * u[j] * w * CM + np.array([0, 0, v[i] * h * CM])
            hit = o.core.tree.ray_cast(q + out * 4, -out, 5)
            B[i, j] = q + out * ((4 - hit[3]) if hit[0] is not None else -1)
    d = (B - c) @ out
    d = np.maximum.accumulate(np.maximum(d, np.median(d) - .1) + np.arange(n)[:, None] * .012, 0) - np.arange(n)[:, None] * .012
    B = c + sd * (u[None, :, None] * w * CM) + np.array([0, 0, 1.0]) * (v[:, None, None] * h * CM) + out * d[..., None]
    F = B + out * ((.7 + puff * np.sin(np.pi * (u + .5))[None] * np.sin(np.pi * (v + .5) * .9 + .1)[:, None]) * CM)[..., None]

    def face(G, mt, t):
        g = grid(G[::-1], mat=mt)
        return thicken(g if (g.normals() @ out).sum() > 0 else g.flip(), t * CM, 0)
    q = [face(F, mat, .35), tube(np.concatenate([F[:, 0], F[-1, 1:], F[::-1, -1][1:], F[0, ::-1][1:-1]]), .5 * CM, 7, trim_, closed=True, caps=False)]
    if panel:
        k = max(2, int(round(panel[0] * (n - 1))))
        q.append(face(F[-k - 1:, 0:] + out * .4 * CM, panel[1], .3))
    g = o.weights(join(q), at=c[None] + RNG(2).normal(0, .2, (12, 3)), rigid=True)
    o.layer(g, label, None, False, grow=False)
    if fringes:
        k = 13 if len(colors) > 1 else max(8, int(w / .8))
        E = path(F[-1] + out * .02, k)
        W = {b: np.full(k, float(x[0])) for b, x in g.w.items()}
        for j, col in enumerate(colors):
            i = slice(j, None, len(colors))
            fringe(o, None, None, fringes, "strand " + col, w=.5, twist=twist, jitter=.05, out=.1, on=(E[i], np.repeat(out[None], len(E[i]), 0), {b: x[i] for b, x in W.items()}), label=label, seed=j)
    return g


def bandolier(o, side=1, mt="floral", pal="floral", ground=None, bag=(24, 28), strap_=8.5, z=6.9, low=-86, fringes=14, kind="bead", trim_="wool #a5281f", label="bandolier"):
    """beaded shoulder bag: wide strap over one shoulder (side 1 = left), pocket on the other hip with floral or geometric beadwork and tassels"""
    sling(o, side, low, z + 1.0, strap_, beads(mt, strap_, 120.0, pal, kind, seed=2), label=label, trim_=trim_)
    return hung_bag(o, low if side > 0 else -low, z, bag[0], bag[1], beads(mt, float(bag[0]), float(bag[1]), pal, kind, seed=3), None, fringes, trim_=trim_, label=label)


def pipe_bag(o, angle=-62, z=6.7, mt="buckskin #d2bd90", style="lakota", pal="lakota", w=15, h=44, fringes=24, label="pipe_bag"):
    """long hide bag for pipe and tobacco on the belt: beaded lower part, long fringes"""
    m = stuff(mt)
    return hung_bag(o, angle, z, w, h, m, (.42, beads(style, float(w), h * .42, pal, seed=5)), fringes, (tone(mt, .97),), m, 1.1, 0, label)


def knife_sheath(o, angle=64, z=7.75, style="lakota", pal="lakota", mt="leather #5a3a22", handle="wood #5a3a22", L=24, turn=-12, fringes=7, label="knife"):
    """butcher knife in a hide sheath at the belt. style: a bead pattern, "tacks" (brass tacks) or None (plain)"""
    w = lambda t: np.interp(t, [0, .12, .5, .9, 1], [3.6, 3.7, 3.1, 1.9, .9])
    t = np.linspace(0, 1, 14)
    P = np.concatenate([np.stack([w(t), -t * L], 1), np.stack([-w(t) * .8, -t * L], 1)[::-1]])
    q = [plate([tuple(p) for p in P], 1.1, stuff(mt), bevel=.2, plane="yz").move(.55, 0, 0)]
    if style == "tacks":
        q += [ball(.42, "brass wear=.4", 8).scale((.5, 1, 1)).move(1.15, s * (w(a) * (1 if s > 0 else .8) - .75), -a * L) for a in np.linspace(.03, .92, 11) for s in (1, -1)]
        q += [ball(.42, "brass wear=.4", 8).scale((.5, 1, 1)).move(1.15, 0, -a * L) for a in (.12, .3, .48, .66)]
    elif style:
        G = np.array([[(1.22 + .25 * math.cos(u * 1.4), (u * (.9 if u > 0 else .72)) * w(a), -a * L) for u in np.linspace(-1, 1, 7)] for a in np.linspace(.01, .95, 14)])
        g = grid(G * CM, mat=beads(style, 7.0, float(L), pal, seed=6)).scale(1 / CM)
        q.append(g if g.normals()[:, 0].sum() > 0 else g.flip())
    H = [(-2.2, 1.5), (0, 1.45), (4, 1.15), (8, 1.35), (10.2, 1.7), (11, 1.2)]
    q.append(tube(np.array([(.75, -.2 + .02 * a * a, a) for a, _ in H]), [r * .95 for _, r in H], 10, handle, ry=.92))
    q += [ball(.32, "brass", 6).scale((.5, 1, 1)).move(1.42, -.15 + .02 * a * a, a) for a in (1.2, 4.2, 7.2)]
    if fringes:
        rng = RNG(3)
        q += [tube(np.array([(.5, y, -a * L), (.8, y - .8, -a * L - fringes * .5), (.6, y - .7 + rng.normal(0, .3), -a * L - fringes * rng.uniform(.8, 1.05))]), [.2, .2, .1], 4, "strand " + tone(mt, 1.6)) for a in np.linspace(.55, .97, 9) for y in (-w(a) * .8,)]
    return o.put(join(q).scale(CM), angle, z, turn=turn, label=label)


def cartridge_belt(o, z=7.8, width=7.0, mt="leather #6a4526", tilt=2.5, rounds=(.05, .95), pitch=1.55, L=6.4, buckle="brass", label="cartridge_belt", **kw):
    """belt with rounds in sewn loops, 1870-1915; rounds: from which to which share of its length (0 = back), None: empty"""
    from . import gear
    r = belted(o, z, width, mt, buckle, tilt=tilt, label=label, **kw)
    P, N = r[1], r[2]
    if rounds:
        a = np.degrees(np.arctan2(P[:, 1], P[:, 0] - .3)) % 360
        i = int(np.abs(a).argmin() if min(a) < 5 else a.argmin())
        P, N = np.roll(P, -i, 0), np.roll(N, -i, 0)                 # begins and ends at the buckle
        gear.cartridges(o, P, N, rounds[0], rounds[1], pitch, L, r=.52, loop=2.4, m=tone_text(mt, .85), label=label)
    return r


def tone_text(m, f):
    """the same material text with a brighter or darker colour"""
    return " ".join(tone(m, f) if w[0] == "#" else w for w in m.split())


def sling(o, side=1, low=-86, z=7.4, w=6.0, mt="leather #6a4526", label="sling", trim_=None, over_=.95, thick=.35):
    """strap over one shoulder with a pattern on it"""
    r = o.sling(side, low if side > 0 else -low, z, w, stuff(mt), over=over_, thick=thick, label=label)
    if trim_:
        p, P, N = r
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
        S = np.cross(N, T)
        for s in (1, -1):
            g = tube(P + S * (s * w * .5 * CM), .28 * CM, 6, trim_, closed=True, caps=False)
            o.layer(o.weights(g, smooth=2), label, None, False, grow=False)
    return r


# ================================================================ robes, skins, capes
def around(o, c, a, z):
    """places on the shell of c at angles a (degrees) and heights z round the trunk"""
    a, z = np.broadcast_arrays(np.radians(np.asarray(a, float)), np.asarray(z, float))
    h = z.ravel()
    m = c.axes["mid"](h)
    d = np.stack([np.cos(a).ravel(), np.sin(a).ravel(), 0 * h], 1)
    M = np.stack([m, 0 * m, h], 1)
    P = shoot(c, M + d * 6, -d, 6.0)
    bad = np.isnan(P[:, 0])
    if bad.any():
        t = c._tree()[0]
        P[bad] = [tuple(t.find_nearest(q)[0]) for q in (M + d * 1.6)[bad]]
    return P.reshape(a.shape + (3,))


def bandstrip(o, c, z=8.3, a=(95, 265), w=7.5, style="lakota", pal="lakota", kind="bead", discs=4, r=6.0, drop=0.0, seed=0):
    """beaded band across a robe or blanket with round pieces on it (blanket strip); a: from angle to angle, drop: cm it hangs lower in the middle"""
    u = np.linspace(a[0], a[1], 60)
    k = np.linspace(-1, 1, 60)
    L = around(o, c, u, Z(z) - drop * CM * (1 - k * k))
    strip(o, c, L, style, w, pal, kind, seed=seed)
    for i in range(discs):
        j = int(np.interp((i + .5) / discs, [0, 1], [2, 57]))
        t, q = np.linspace(0, 2 * np.pi, 33), np.linspace(.02, 1, 6)
        T = unit(L[j + 1] - L[j - 1])
        B = L[j] + q[:, None, None] * r * CM * (np.cos(t)[None, :, None] * T + np.sin(t)[None, :, None] * np.array([0, 0, 1.0]))
        uv = np.stack([(q[:, None] * np.cos(t) * .5 + .5) * 2 * r * CM, (q[:, None] * np.sin(t) * .5 + .5) * 2 * r * CM], -1)
        sheet(o, c, B, beads("rosette", 2.0 * r, 2.0 * r, pal, kind, size=.26, lane=99, seed=seed), .45, .4, c.label + "_strips", uv)


def robe(o, style="shoulder", side=1, out="hide", hide="#cdb68a", hair="#35241a", tip="#5a4230", hem="calf", length=4.0, n=6500, art=None, strip_=None, collar=True, belt=None, mt=None, seed=0, label="robe", low=2.0, **kw):
    """buffalo robe or blanket. style: shoulder (over one shoulder, 1 = left, the other arm free), cape (hangs behind from both shoulders), hips (wrapped round the hips, the upper part turned down over a belt).
    out: hide or hair, what shows outside; art: painting on the hide (robe_sun, robe_deeds, robe_box); strip_: beaded band across the back; mt: another material (a blanket: no hair);
    n: tufts of hair; collar: the upper edge is turned over"""
    fur_ = mt is None
    m = stuff(mt) if mt else stuff("pelt " + hair) if out == "hair" else hidemat(hide)
    if art:
        m = painted(m if not fur_ else "buckskin " + hide, art)
    f = "wool" if mt else "suede"
    base_ = dict(fabric=f, h=.15, thick=.45 if mt else .8)
    if style == "shoulder":
        c = o.mantle(label, m, side, hem, 2.5, 6, (1.03, 1.08, 1.12), low, False, **{**base_, **kw})
        top_ = "open"
    elif style == "cape":
        c = cape(o, label, m, hem, **{**dict(side=98, front=34, ease=3.0, flare=13, full=(1.04, 1.18)), **base_, **kw})
        top_ = "neck"
    else:
        c = o.skirt(label, m, waist=8.25, hem=hem, **{**dict(ease=2.6, flare=9, full=(1.02, 1.12), vents=[(24, 8.1, 5)]), **base_, **kw})
        top_ = "waist"
    if art:
        flatten(o, c, "robe", side=98 if style == "cape" else 0)
    if fur_ and out == "hair":
        fur(o, c, length, n, hair, tip, seed=seed, label=label + "_fur", clump=.55, lift=.42)
        for e in ("hem", "front", "open", "vent0"):
            furedge(o, c, e, length, hair, tip, .7, .6, .5, label=label + "_fur", seed=seed)
    elif fur_:
        for e in ("hem", "front", "open", "vent0"):
            furedge(o, c, e, length * .8, hair, tip, .45, .8, -.15, label=label + "_fur", seed=seed)
    if strip_:
        bandstrip(o, c, style=strip_, seed=seed)
    if collar:
        try:
            P = c.edge(top_, n=40)[0]
        except ValueError:
            P = None
        if P is not None:
            if fur_:
                furroll(o, P[1:-1], 3.6, 3.4, hair, tip, 2600 if style != "cape" else 1500, closed=style == "hips", label=label + "_fur", seed=seed)
            else:
                o.bundle(P[1:-1], m, 3.0, 4, label=label, closed=style == "hips")
    if belt:
        o.belt("waist" if style != "hips" else 8.0, 5, stuff(belt))
    return c


def skin_shape(kind="wolf"):
    """outline of a whole skin on the back: half width (units) at heights, legs, end of the tail"""
    return dict(wolf=([(3.0, .0), (4.7, .12), (5.0, .46), (5.6, .74), (6.6, .80), (7.6, .86), (8.6, 1.10), (9.4, 1.42), (10.2, 1.60), (11, 1.6)], 4.15), bear=([(3.4, 0), (4.0, .5), (4.6, 1.1), (6, 1.3), (8, 1.35), (9.4, 1.6), (11, 1.6)], 3.3),
                deer=([(3.8, 0), (5.2, .2), (5.6, .7), (7, .85), (8.8, 1.1), (9.6, 1.4), (11, 1.6)], 4.4))[kind]


def wolf_skin(o, color="#6f675b", tip="#b7ab95", back_="#2b2724", kind="wolf", n=6500, length=4.6, tail=True, paws=True, label="wolfskin", seed=0, **kw):
    """whole skin of a wolf (kind bear, deer) on the back, the forelegs over the shoulders to the breast; the head on top of the man's head is headgear"""
    W, zl = skin_shape(kind)
    hs = [a for a, _ in W]
    ws = [b for _, b in W]

    def shape(P):
        y, z = np.abs(P[:, 1]), P[:, 2]
        body_ = y - np.interp(z, hs, ws)
        d = np.array([y - .80 - .10 * (6 - z), z - 5.4])
        leg = np.maximum(np.abs(y - .74 - .10 * (5.6 - z)) - .20 + .02 * (5.6 - z), zl - z)      # hind legs
        return np.minimum(body_, np.where(z < 6.0, leg, 9)) + .04 * wave(z * 5 + P[:, 1], seed)
    c = cape(o, label, stuff("pelt " + color), zl - .3, **{**dict(side=118, front=52, ease=2.0, flare=4, full=(1.03, 1.08), fabric="suede", thick=.6, h=.14, cuts=dict(pelt=shape)), **kw})
    L = lambda B: length * np.interp(B[:, 2], [4, 6, 9, 10.5], [.55, .85, 1.15, 1.25])
    dark = lambda B: np.clip(1.25 - np.abs(B[:, 1]) / .62, 0, 1) * step(B[:, 2], 5.4, 6.6)
    fur(o, c, L, n, color, tip, seed=seed, label=label, clump=.5, lift=.38, where=lambda B: 1 - .75 * dark(B))
    fur(o, c, lambda B: L(B) * 1.05, int(n * .35), back_, None, seed=seed + 1, label=label, clump=.5, lift=.40, where=dark)
    furedge(o, c, "pelt", 3.6, color, tip, .6, .7, .4, label=label)
    if tail:
        q = path([(P := o.core.near([[-2.2, 0, 5.1]])[0][0]) + (-.12, 0, 0), P + (-.22, .02, -.6), P + (-.20, .06, -1.4), P + (-.16, .10, -2.2)], 16)
        g = tube(q, np.interp(np.linspace(0, 1, 16), [0, .15, .6, 1], [.09, .16, .20, .04]), 10, stuff("pelt " + color))
        g = o.weights(g, at=np.repeat(np.array([P]), 4, 0) + RNG(1).normal(0, .1, (4, 3)), rigid=True)
        o.layer(g, label, None, False, grow=False)
        fur(o, g, 5.0, 900, color, back_, label=label, lift=.3, seed=seed + 2)
    if paws:
        for s in (1, -1):
            g = o.hang(24 * s, 10.25, 32, 6.5, stuff("pelt " + color), folds=1, depth=.4, grow=.62, thick=.6, label=label, seed=seed + s + 2, wave=.4, slant=s * 1.5)
            fur(o, g, 2.4, 800, color, tip, label=label, seed=seed + 4 + s, lift=.3)
            e = g.v[g.v[:, 2] < g.v[:, 2].min() + .12].mean(0)
            q = [ball(2.7 * CM, stuff("pelt " + color), 12, (.62, .95, .8)).move(*e)]
            for k in range(4):
                x = (k - 1.5) * .95 * CM
                q.append(tube([e + (.10, x, -.10), e + (.17, x, -.19), e + (.16, x * 1.05, -.27)], [.035, .028, .006], 6, "horn #2a221c"))
            hold(o, join(q), e, label)
    return c


def trailing_sash(o, mt="stroud #a3211e", w=14, side=-1, trail=80, bands="bands", pal="whitequill", feathers=9, z=7.4, fringes=12, label="sash", seed=0):
    """sash of the bravest men: over one shoulder (-1 = right), its long end trails on the ground behind, where it is staked down in battle; with quilled bands and feathers"""
    a = -80 * side
    sling(o, side, a if side > 0 else -a, z, w * .8, mt, label=label, thick=.3)
    p, n_ = (np.array(q).reshape(3) for q in o.spot(np.array([a - side * -25.0]), np.array([z])))
    out = unit(p * (0, 1, 0) + (-.35, 0, 0))
    s = np.sign(p[1])
    P = path([p + out * .10, p + out * .16 + (-.05, 0, -1.2), (p[0] - .30, p[1] + .22 * s, 3.6), (p[0] - .75, p[1] + .35 * s, 1.3), (p[0] - 1.35, p[1] + .45 * s, .30), (p[0] - 2.2, p[1] + .55 * s, .075), (p[0] - 2.2 - trail * CM * .6, p[1] + .85 * s, .06), (p[0] - 2.2 - trail * CM, p[1] + .6 * s, .06)], 80)
    t = np.linspace(0, 1, len(P))
    T = unit(np.gradient(P, axis=0))
    k = step(t, .42, .66)[:, None]
    N = unit(out * (1 - k) + np.array([0, 0, 1.0]) * k)
    N = unit(N - T * (N * T).sum(1, keepdims=True))
    S = np.cross(N, T)
    u = np.linspace(-.5, .5, 17)
    amp = np.interp(t, [0, .1, .45, .7, 1], [.5, 1.3, 1.5, .45, .25])
    f = np.sin(u[None] * 11 + 1.4 * wave(t * 9, seed)[:, None]) * .5 + .5
    wd = w * np.interp(t, [0, .12, .6, 1], [.55, .72, .92, 1.0])
    V = P[:, None] + S[:, None] * (u[None] * wd[:, None] * CM)[..., None] + N[:, None] * (amp[:, None] * f * CM)[..., None]
    V[..., 2] = np.maximum(V[..., 2], .035)
    g = grid(V, mat=stuff(mt))
    g = g if (g.normals() * np.repeat(N, 17, 0)).sum() > 0 else g.flip()
    q = [thicken(g, .28 * CM, 0)]
    if bands:                                                   # quilled bars across
        for x in np.linspace(.18, .94, 7):
            i = int(x * 79)
            r = slice(max(0, i - 1), i + 2)
            q.append(thicken(grid(V[r] + N[r][:, None] * .30 * CM, mat=beads(bands, w * 1.0, 5.0, pal, "quill")), .2 * CM, 0))
            q[-1] = q[-1] if (q[-1].normals()[:51] * np.repeat(N[r], 17, 0)).sum() > 0 else q[-1].flip()
    p_ = join(q)
    e = V[-1]
    if fringes:
        p_ = p_ + strands(even(e, .7), T[-1], fringes, (0, 0, 1.0), w=.45, fall=.05, seg=4, mt="strand " + tone(mt, .9), turn=.3)
    if feathers:
        fe = feather_part()
        for j in range(feathers):
            i = int(np.interp(j, [0, feathers - 1], [22, 74]))
            d = unit(S[i] * s * .7 + T[i] * .7)
            F = np.eye(4)
            F[:3, :3], F[:3, 3] = np.stack([d, np.cross(N[i], d), N[i]], 1), V[i, 8 + 6 * int(s)] + N[i] * .5 * CM
            p_ = p_ + fe.xf(F)
    x = step((p[2] - p_.v[:, 2]), 1.6, 6.4)
    p_.w = dict(Pelvis=(1 - x), Root=x)
    o.layer(p_, label, None, False, grow=False)
    return p_


def feather_part(L=26.0, w=4.2, color="#e6dfcd", tip="#241c17", tuft="#a5211f", n=14):
    """eagle feather along +x lying in the plane z = 0, quill at the origin; units"""
    t = np.linspace(0, 1, n)
    prof = np.sqrt(np.clip(np.sin(np.pi * np.clip(t * .93 + .07, 0, 1) ** .8), 0, 1))
    v = np.array([-1, -.5, 0, .5, 1])
    z = .10 * (1 - v ** 2)[None] * w + .16 * L * .25 * (t ** 2)[:, None]
    V = np.stack([np.repeat((3 + t * (L - 3))[:, None], 5, 1) + .10 * w * np.abs(v)[None] * (1 - t)[:, None], v[None] * w / 2 * (prof * np.where(t < .1, t * 6 + .4, 1))[:, None], z], -1) * CM
    uv = np.stack(np.broadcast_arrays(t[:, None], v[None]), -1)
    g = grid(V, mat="feather %s tip=%s" % (color, tip), uv=uv)
    q = tube(np.array([(0, 0, 0), (L * .5, 0, .10 * w * .6), (L * .98, 0, .04 * L)]) * CM, np.array([.17, .13, .04]) * CM, 6, "bone #d8cba8")
    out = [thicken(g, .06 * CM, 0), q]
    if tuft:
        out.append(tube(np.array([(-.6, 0, 0), (1.2, 0, .1), (3.4, 0, .1)]) * CM, np.array([.28, .5, .42]) * CM, 8, tuft if " " in tuft else "wool " + tuft))
    return join(out)


def hair_plates(o, n=9, r=(5.2, 2.4), z=(10.9, 5.4), mt="silver", strap_="stroud #8c1d1f", y=0.0, tail="#17110d", label="plates", kind="plate"):
    """row of round silver plates, large to small, on a strap hanging down the back from the hair (Comanche, Kiowa, Lakota)"""
    H = np.linspace(Z(z[0]), Z(z[1]), 40)
    P = falls(o, np.repeat(np.linspace(-1, 1, 5)[None] * r[0] * .55 * CM + y * CM, 40, 0), H[:, None], back=True)
    P[..., 0] = P.min(1, keepdims=True)[..., 0] - .06
    g = grid(P[::-1], mat=stuff(strap_))
    g = g if g.normals()[:, 0].sum() < 0 else g.flip()
    q = [thicken(g, .3 * CM, 0)]
    R = np.linspace(r[0], r[1], n)
    c = np.cumsum(np.concatenate([[R[0]], R[:-1] + R[1:]])) - R[0]
    c = c / c[-1] * (Z(z[0]) - Z(z[1]) - r[1] * CM * 1.2)
    rn = RNG(3)
    for i in range(n):
        h = Z(z[0]) - .10 - c[i]
        x = np.interp(-h, -H, P[:, 2, 0])
        q.append(disc_part(R[i], mt, kind, .25).rot("x", rn.uniform(0, 40)).rot("y", rn.uniform(-3, 3)).rot("z", 180 + rn.uniform(-4, 4)).scale(CM).move(x - .03, y * CM, h))
    p = o.weights(join(q), smooth=2)
    drop_ = [b for b in p.w if b[1:] in ("Arm", "Forearm", "Leg", "Shin")]
    for b in drop_:
        k = "Pelvis" if b[1:] in ("Leg", "Shin") else "Ribcage"
        p.w[k] = p.w.get(k, 0) + p.w.pop(b)
    o.layer(p, label, None, False, grow=False)
    if tail:
        e = P[-1, 2]
        m = 90
        on = (np.repeat(e[None], m, 0) + RNG(4).normal(0, .06, (m, 3)) * (.4, 1.4, .3), np.repeat([[-1.0, 0, 0]], m, 0), {"Pelvis": np.ones(m)})
        fringe(o, None, None, 26, "strand %s rough=.42" % tail, w=.35, sides=1, on=on, out=.1, label=label)
    return p


def belted(o, z="waist", width=5.0, mt="leather #3d2717", metal="brass", angle=0, label="belt", tongue=True, **kw):
    """leather belt with a frame buckle (metal None: none)"""
    r = o.belt(z, width, mt, label=label, **kw)
    if metal:
        P, N = r[1], r[2]
        a = np.degrees(np.arctan2(P[:, 1], P[:, 0] - .3))
        i = np.abs((a - angle + 180) % 360 - 180).argmin()
        n = unit(N[i] * (1, 1, .2))
        w, h = width * .62, width * .66
        q = tube(np.array([(0, y, z_) for y, z_ in ((-w, -h), (w, -h), (w, h), (-w, h))]), .28, 8, metal, closed=True, caps=False, ry=.36) + tube([(.05, -w, 0), (.30, 0, .1), (.12, w, 0)], .17, 6, metal)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([n, unit(np.cross((0, 0, 1.0), n)), np.cross(n, unit(np.cross((0, 0, 1.0), n)))], 1), P[i] + n * .45 * CM
        hold(o, q.scale(CM).xf(m), P[i], label)
    return r


def conchos(o, z="waist", n=9, r=3.4, w=5, mt="leather #2a1a12", metal="silver", label="belt", **kw):
    """belt with round silver plates"""
    p, P, N = o.belt(z, w, mt, label=label, **kw)
    return o.string(disc_part(r, metal, "concho", .15).scale(CM), P, N, n + 1, 0, 1 - .0001, label=label)


# ================================================================ more shirts, coats, dresses
def ghost_shirt(o, mt="buckskin #cfb58a", art="ghost", fringes=True, z=5.35, ease=4.0, feathers=False, worn=.8, swap=None, chest=True, seed=0, label="shirt", **kw):
    """painted shirt of the Ghost Dance: hide or muslin ("muslin #ded5bd"), art: ghost (blue neck with stars, eagles, turtle) or ghostcloth (blue yoke, great eagle, moon, hail); chest: fringes sewn on in a V; feathers: eagle feathers at the sleeves"""
    hide_ = mt.split()[0] in ("buckskin", "suede", "hide")
    c = o.top(label, painted(mt, art, worn, swap), "suede" if hide_ else "canvas", dict(chest=ease, waist=ease + 1.5, hip=ease + 2), z, 7, .9, .90, (4.5, 6, 7), (9.7, 6), vents=[(90, "hip", 3), (-90, "hip", 3)], full=(1.06, 1.12, 1.12), slack=(1.01, 1.04), pins=("neck",), **{**dict(h=.145), **kw})
    flatten(o, c)
    hs = "strand " + tone(mt, .97 if hide_ else .92)
    if fringes:
        cutfringe(o, c, "hem", 11, mt, seed)
        cutfringe(o, c, "cuff", 7, mt, seed)
        for s in (1, -1):
            fringe(o, c, limb_line(o, c, .05, .84, 112, s, n=50), 17, hs, gap=.6, seed=seed + s, lean=(-.12, .15 * s, 0))
            if chest:
                for b in (False, True):
                    y = np.linspace(17, 1.0, 26) * CM * s
                    fringe(o, c, o.front(c, y, np.linspace(10.15, 8.95, 26), b), 13, hs, gap=.6, seed=seed + 3 + s, ends=(1.1, 1, .8))
        o.trim(c, "neck", "stroud #a5281f", 1.2, inset=.1)
    if feathers:
        fe = feather_part(20, 3.4)
        for s in (1, -1):
            for t in (.18, .34, .50):
                B = on_limb(o, c, np.array([t]), np.array([100.0]), s)
                p, n = c.at(B, c.thick + .3 * CM)
                d = unit(np.array([-.15, .25 * s, -1.0]))
                m = np.eye(4)
                y = unit(np.cross(n[0], d))
                m[:3, :3], m[:3, 3] = np.stack([d, y, np.cross(d, y)], 1), p[0]
                q = fe.xf(m)
                q.w = {b: np.full(len(q.v), float(x[0])) for b, x in o._from(c, p).items()}
                o.layer(q, label + "_feathers", None, False, grow=False)
    return c


def comanche_shirt(o, hide="buckskin #c9b27a", paint="#7d8f5c", fringe_l=30, bead=("bars", "comanche"), z=6.0, seed=0, label="shirt", **kw):
    """close hide shirt of the southern Plains: long twisted fringes at shoulders and elbows, narrow bead edges, green, yellow or blue paint"""
    c = war_shirt(o, hide, upper=paint, strips=None, fringes=None, bib_=None, hem="natural", z=z, tabs=9, ease=2.5, arm=(3, 3.2, 3.0), sides=7.6, seed=seed, label=label, flare=3, **kw)
    hs = "strand " + tone(hide, .95)
    for s in (1, -1):
        L = over(c, 17.5 * s, 9.1, 9.1, 50)
        fringe(o, c, L, fringe_l * .8, hs, gap=.55, w=.30, twist=.8, seed=seed + s, lean=(0, .22 * s, 0))
        fringe(o, c, limb_line(o, c, .40, .62, 125, s, n=30), fringe_l, hs, gap=.42, w=.30, twist=.8, seed=seed + 4 + s, lean=(-.25, .12 * s, 0), ends=(.7, 1, .7))
        fringe(o, c, limb_line(o, c, .64, .88, 125, s, n=30), fringe_l * .45, hs, gap=.6, w=.30, twist=.8, seed=seed + 6 + s, lean=(-.25, .12 * s, 0))
        if bead:
            strip(o, c, line_band(o, c, L, 1.6, 3), bead[0], 1.6, bead[1], lift=.2, seed=seed)
            strip(o, c, limb_band(o, c, .12, .86, 1.6, 95, s, n=50, cols=3), bead[0], 1.6, bead[1], lift=.2, seed=seed)
    bib(o, c, hide if " " in hide else "buckskin " + hide, 7.5, 13, "triangle", edge=bead[1] if bead else None, fringes=hs, seed=seed)
    return c


def elk_dress(o, mt="stroud #23304e", hem="shin", rows=7, teeth="bone #e9dcc0", edge="#a5231f", yoke=None, sleeve=.40, belt_="conchos", fringes=None, gap=4.2, seed=0, label="dress", **kw):
    """woman's dress with wide open sleeves. Cloth with rows of elk teeth, or hide (mt buckskin) with yoke=(style, palette): the whole upper part covered with beads; fringes: cm at hem and sleeves"""
    hide_ = mt.split()[0] in ("buckskin", "suede", "hide")
    ar = []
    if yoke:
        ar = [(lambda P: 9.05 + .10 * np.cos(P[:, 1] * 3.5) - P[:, 2] - .2 * np.clip(np.abs(P[:, 1]) - 1.3, 0, 2), beads(yoke[0], 26.0, 26.0, yoke[1], size=.26, lane=9))]
    c = o.top(label, stuff(mt), "suede" if hide_ else "wool", dict(chest=3.5, waist=4.5, hip=5), hem, 15, .9, sleeve, (6, 13, 17), (9.7, 0), full=(1.06, 1.10, 1.18), slack=(1.0, 1.02), pins=("neck",), cinch=("waist",) if belt_ else (), areas=ar, **{**dict(h=.15), **kw})
    if rows and not yoke:
        t = ball(1.0, teeth, 8).scale((.45, .62, .95)).scale(.95 * CM)
        t.at["tint"] = np.repeat(np.where(t.v[:, 2] > .3 * CM, -.35, 0)[:, None], 3, 1)
        q, rng = [], RNG(seed)
        for b in (False, True):
            for i in range(rows):
                h = 10.35 - i * .27
                w = min(1.25 + i * .32, 2.75 if h > 8.7 else 1.45)
                y = np.arange(-w, w + .01, gap * CM) + (gap * CM / 2 if i % 2 else 0)
                B = o.front(c, y, h - .10 * np.maximum(np.abs(y) - 1.0, 0) ** 1.5 * 1.8, b)
                P, N = c.at(B, c.thick + .30 * CM)
                W = o._from(c, P)
                for j in range(len(y)):
                    n = unit(N[j])
                    d = unit(np.array([0, 0, -1.0]) - n * -n[2] + rng.normal(0, .10, 3))
                    m = np.eye(4)
                    m[:3, :3], m[:3, 3] = np.stack([n, np.cross(-d, n), -d], 1), P[j] + d * .6 * CM
                    q.append(t.xf(m).skin({k: float(x[j]) for k, x in W.items() if x[j] > .02}))
        o.layer(join(q), label + "_teeth", None, False, grow=False)
    if edge:
        for e, w in (("hem", 3.0), ("cuff", 2.4), ("neck", 1.4)):
            o.trim(c, e, stuff("stroud " + edge) if edge[0] == "#" else edge, w, inset=.2)
    if fringes:
        cutfringe(o, c, "hem", fringes, mt if hide_ else "#c2a273", seed)
        cutfringe(o, c, "cuff", fringes, mt if hide_ else "#c2a273", seed)
    if belt_ == "conchos":
        conchos(o, "waist", 10, 3.2, 6)
    elif belt_:
        o.belt("waist", 7, stuff(belt_))
    return c


def boot_trousers(o, m, top=41, ease=None, label="trousers", **kw):
    """trousers stuck into boots whose shaft is top cm high (riding boot 41, cowboy boot 34)"""
    t = .5 + .5 * (3.85 - top * CM) / 2.8
    e = ease or {0: 2.2, .25: 2.8, .45: 2.2}
    return o.legs(label, m, ease=e, **{**dict(tuck=max(.54, t - .045), length=t + .085, full=(1.06, 1.12)), **kw})


def trade_shirt(o, mt="calico #8a2a2c pat=sprig c2=#e6dcc4 c3=#2a3a5a", hem="seat", placket=22, collar=4.0, cuff=5, sleeve=.93, ease=3.2, tucked=False, ribbons=None, buttons="bone", open_=6, seed=0, label="shirt", **kw):
    """trader's cotton shirt, printed or striped, worn loose over leggings; tucked: short, for trousers put on afterwards; ribbons: colours of silk ribbons hanging from the yoke; open_: cm the neck stands open"""
    c = o.top(label, stuff(mt), "cotton", dict(chest=ease, waist=ease + 1, hip=ease + 1.4), "hip" if tucked else hem, 3.5, .7, sleeve, (3.6, 4.2, 2.0), (7.6, open_), vents=[] if tucked else [(90, "hip", 2.5), (-90, "hip", 2.5)], full=(1.12, 1.22, 1.14), slack=(1.02, 1.07), **{**dict(h=.13), **kw})
    if placket:
        z1 = 10.55 - open_ * CM
        o.flat(c, -1.7, 1.7, z1 - placket * CM, z1, c.part.mats[0], lift=.10, thick=.15)
        if buttons:
            o.row(c, 0, z1 - 2 * CM, z1 - (placket - 3) * CM, max(2, placket // 7), buttons, .55, kind="flat")
    if collar:
        o.collar(c, 2.6, collar, thick=.18, point=1.2, spread=.8)
    if cuff:
        o.cuffs(c, cuff, out=.05, flare=0, thick=.2, up=False)
    if ribbons:
        for s in (1, -1):
            for k, r in enumerate(ribbons):
                for b in (False, True):
                    y = np.array([(5 + 4.5 * k) * s]) * CM
                    B = o.front(c, np.repeat(y, 1), np.array([9.75 - .12 * k]), b)
                    P, N = c.at(B, c.thick + .1)
                    on = (P, N, o._from(c, P))
                    fringe(o, None, None, 24, "silkstrand " + r, w=2.0, t=.10, sides=4, on=on, out=.12, seg=8, vary=.25, turn=.05, curl=.03, taper=1.0, label=label + "_ribbons", seed=k + 3)
    return c


@kind("silk")
def m_silkstrand(name, c="#a5281f", **kw):
    """silk ribbon"""
    n = mat.Net(name)
    c = rgb(c)
    return n.finish(n.mix(n.noise(2.5, 3, .6), shade(c, .8), shade(c, 1.15)), .38, 0, None, Sheen_Weight=.4, Specular_IOR_Level=.5, Anisotropic=.4)


def vest(o, mt="wool #26262a", bead=None, pal="lakota", lining="cotton #8a7a62", hem=7.35, gap=(3, 2.2, 5), edge=None, buttons=None, pockets=True, fringes=None, ease=1.8, floral=None, seed=0, label="vest", **kw):
    """waistcoat worn open. bead: chart() style for a fully beaded one (lakota, steps, cross) with palette pal; floral: palette of flowers beaded on both fronts; gap: half opening at neck, waist, hem"""
    m = beads(bead, 22.0, 24.0, pal, size=.24, lane=9, seed=seed) if bead else stuff(mt)
    c = o.top(label, m, "felt" if bead else fab(mt, "wool"), dict(chest=ease, waist=ease + .4, hip=ease + 1), hem, 1.5, .6, None, neck=(9.6, 9), front=[("neck", gap[0]), ("waist", gap[1]), (hem, gap[2])], full=(1.0, 1.0, 1.0), pins=("neck", "armhole"), **{**dict(h=.14, thick=.5 if bead else .35), **kw})
    if edge or bead:
        for e in ("front", "hem", "neck", "armhole"):
            o.trim(c, e, stuff(edge or "stroud #a5231f"), .9, inset=0, thick=.12)
    if floral:
        for s in (1, -1):
            y0, y1 = sorted((s * (gap[1] + 1.6), s * 14.5))
            for z0, z1 in ((7.75, 8.75), (8.95, 9.75)):
                sheet(o, c, o.front(c, np.linspace(y0, y1, 9)[None].repeat(10, 0) * CM, np.linspace(z0, z1, 10)[:, None].repeat(9, 1)), beads("floral", 12.0, 13.5, floral, seed=seed + (s > 0)), .12, .15, label + "_beads")
    if pockets and not bead and not floral:
        for s in (1, -1):
            o.flat(c, s * 9.5 - 4, s * 9.5 + 4, 8.08, 8.24, c.part.mats[0], lift=.15, thick=.2)
    if buttons:
        o.row(c, gap[1] + 1.4, 9.2, 7.75, 5, buttons, .8)
    if fringes:
        cutfringe(o, c, "hem", fringes, "#c2a273", seed)
    return c


def capote(o, mt="blanket #dcd3bc", stripes=("#1c2a55",), hem="knee", sash_="wool #a5231f", hood=True, fringes=True, ease=3.5, sleeve=.95, seed=0, label="capote", trim_=None, **kw):
    """blanket coat (capote) of traders, trappers and northern peoples: stripes of the trade blanket round hem and cuffs, hood lying on the back, fringed shoulder seams, held by a sash"""
    zh = Z(hem)
    ar = []
    for i, k in enumerate(stripes):
        m = stuff(mt.split()[0] + " " + k)
        ar.append((lambda P, i=i: np.where(o.is_arm(P), 1, np.abs(P[:, 2] - zh - (.75 + i * .85)) - .27 / (1 + .3 * i)), m))
        ar.append((lambda P, i=i: np.where(o.is_arm(P), np.abs(o.limb_place(P, "arm")[0] - sleeve + .10 + i * .09) - .026, 1), m))
    c = o.top(label, stuff(mt), "felt", dict(chest=ease, waist=ease, hip=ease + 1.5), hem, 11, .5, sleeve, (3.5, 4.2, 4.6), (9.0, 3), front=[("neck", .5), ("waist", .05), ("hip", .6), (hem, 3.0)], full=(1.03, 1.05, 1.14), slack=(1.01, 1.03), cinch=("waist",) if sash_ else (), areas=ar, pins=("neck",), **{**dict(h=.15, thick=.6), **kw})
    if hood:
        hood_down(o, c, stuff(mt))
    else:
        o.collar(c, 3, 6)
    if fringes:
        for s in (1, -1):
            fringe(o, c, over(c, 18.5 * s, 9.9, 9.9, 24), 4.5, "strand " + tone(mt, .92), gap=.45, w=.32, out=.6, fall=.5, lean=(0, .5 * s, 0), seed=seed)
    if trim_:
        for e in ("hem", "cuff", "front"):
            o.trim(c, e, stuff(trim_), 1.6, inset=0)
    if sash_:
        o.sash("waist", 9, sash_, folds=5, depth=.6, tilt=1)
        o.knot(38, 7.95, 5, sash_)
        for i, l in enumerate((34, 27)):
            o.hang(38 + i * 7, 7.9, l, 5, sash_, folds=2, fringe=8, fringe_mat=sash_, seed=i)
    return c


def hood_down(o, c, mt, size=1.0, label=None, fur_=None):
    """an empty hood lying on the shoulders and back"""
    a = np.linspace(-1, 1, 25)
    v = np.linspace(0, 1, 11)
    rows = []
    for t in v:                                                 # from the neck seam out over the back to the rim, folded back up
        w = (.72 + .34 * np.sin(np.pi * min(t * 1.1, 1))) * size
        zz = 10.95 - 1.75 * size * np.sin(t * np.pi * .62) * (1 - .34 * a ** 2)
        x = -.48 - .20 * np.sin(np.pi * t) * size * (1 - a ** 2) + .62 * np.abs(a) ** 2.4
        rows.append(np.stack([x, w * np.sin(a * 1.42), zz], 1))
    V = np.array(rows)
    P = o.core.out(V.reshape(-1, 3), .10)
    d = np.repeat(np.sin(np.pi * v) ** .7, len(a)) * (.14 + .10 * np.abs(np.sin(np.tile(a, len(v)) * 5 + np.repeat(v, len(a)) * 3)))
    n = o.core.near(P)[1]
    P = P + n * d[:, None] * size
    g = grid(P.reshape(V.shape), mat=mt)
    g = g if g.normals()[:, 0].sum() < 0 else g.flip()
    g = o.weights(g, smooth=4)
    s = thicken(g, max(c.thick, .3 * CM), 0)
    o.layer(s, label or c.label + "_hood", None, False, grow=False)
    rim = P.reshape(V.shape)[-1]
    if fur_:
        furroll(o, rim[1:-1] + np.array([-.05, 0, -.02]), 2.4, 3.0, fur_, None, 1400, label=label or c.label + "_hood")
    else:
        o.bundle(rim[1:-1], mt, 1.6, 3, label=label or c.label + "_hood")
    return s


def star_part(r=3.0, mt="silver", n=5, ring_=True, balls=True):
    """star badge in cm, back on x = 0"""
    P = [(r * (1 if i % 2 == 0 else .46) * np.cos(np.radians(90 + i * 180 / n)), r * (1 if i % 2 == 0 else .46) * np.sin(np.radians(90 + i * 180 / n))) for i in range(2 * n)]
    q = [plate(P, .22, mt, bevel=.06, plane="yz").move(.12, 0, 0)]
    if ring_:
        q.append(tube(np.array([(.12, r * 1.02 * np.cos(a), r * 1.02 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)]), .16, 6, mt, closed=True, caps=False))
    elif balls:
        q += [ball(.28, mt, 8).move(.15, *P[i]) for i in range(0, 2 * n, 2)]
    return join(q + [lathe([(r * .42, .2), (r * .40, .30), (0, .32)], 20, mt, "x")])


def police_coat(o, color="#232a44", hem="seat", buttons="brass", n=5, collar=(3.2, 4.2), badge="silver", trousers="#5a6a86", stripe=None, chevrons=None, piping=None, pockets=0, ease=2.4, seed=0, label="coat", closed=True, **kw):
    """blue sack coat of the agency police (1880-1900), also the army's fatigue blouse; badge: metal of a shield on the breast; chevrons: colour of a sergeant's stripes; trousers: colour (None: not made)"""
    if trousers:
        t = o.legs("trousers", "wool " + trousers if trousers[0] == "#" else trousers, ease={0: 2.4, .25: 3, .5: 2.8, .75: 3, 1: 3.4}, full=(1.05, 1.10), areas=[(o.stripe(3.2), "wool " + stripe)] if stripe else ())
    c = o.top(label, "broadcloth " + color if color[0] == "#" else stuff(color), "broadcloth", dict(chest=ease, waist=ease + .8, hip=ease + 1.4), hem, 4, .55, .97, (2.4, 2.8, 2.6), (7.4, 3), front=[("neck", .12), ("rib", .05 if closed else 3), ("waist", .1 if closed else 5), (hem, 2.4 if closed else 9)], full=(1.03, 1.07, 1.06), **{**dict(h=.13), **kw})
    if collar:
        o.collar(c, *collar, point=1.0, spread=.6)
    if n:
        o.row(c, 1.6 if closed else 3, 10.05, 7.9, n, buttons, .95)
    if piping:
        for e in ("front", "cuff"):
            o.trim(c, e, piping, .5, inset=.1)
    for k in range(pockets):
        o.pocket(c, (-1) ** k * 9, 8.0 if k < 2 else 9.4, 13, 14, 5)
    if badge:
        hold(o, shield_part(3.0, badge).scale(CM).xf(_seat(o, 14, 9.35)), _seat(o, 14, 9.35)[:3, 3], label + "_badge")
    if chevrons:
        for s in (1, -1):
            for k in range(3):
                t = .30 - k * .032
                L = [on_limb(o, c, np.array([t - .055 * abs(a) / 34]), np.array([90.0 + a]), s)[0] for a in np.linspace(-34, 34, 15)]
                o.lace(c, np.array(L), "wool " + chevrons, 1.2, label=label + "_chevrons")
    return c


def _seat(o, y, z, back=False, lift=.05):
    """matrix for a flat thing (back on x = 0, looking to +X) lying on the breast at y cm sideways and height z"""
    s = -1 if back else 1
    h = o.core.tree.ray_cast((6 * s, y * CM, Z(z)), (-s, 0, 0))
    n = unit(np.array(h[1]) * (1, 1, .7))
    up = unit(np.array([0, 0, 1.0]) - n * n[2])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([n, np.cross(up, n), up], 1), np.array(h[0]) + n * lift
    return m


def shield_part(r=3.0, mt="silver"):
    """police shield with a raised rim, in cm"""
    P = [(0, 1.0), (.45, .92), (.92, 1.02), (.98, .35), (.72, -.45), (0, -1.12), (-.72, -.45), (-.98, .35), (-.92, 1.02), (-.45, .92)]
    a = plate([(x * r, y * r) for x, y in P], .22, mt, bevel=.06, plane="yz").move(.11, 0, 0)
    e = tube(path(np.array([(.25, x * r * .9, y * r * .9) for x, y in P]), 40, True), .10, 6, mt, closed=True, caps=False)
    return a + e + star_part(r * .42, mt, 5, False, False).move(.22, 0, 0)


# ================================================================ many copies of a small thing
def copies(part, P, X, Zs=None, W=None, tint=0.0, seed=0):
    """part (its back on x = 0, looking to +X, top +Z, units) at every place P, looking along X; Zs: its top direction; W: weights {bone: (n,)}. One fast mesh"""
    P, X = np.asarray(P, float), unit(X)
    n, m = len(P), len(part.v)
    U = np.broadcast_to((0, 0, 1.0) if Zs is None else np.asarray(Zs, float), (n, 3))
    Y = unit(np.cross(U, X) + 1e-9)
    F = np.stack([X, Y, np.cross(X, Y)], 1)                      # rows
    V = (part.v @ F + P[:, None]).reshape(-1, 3)
    lv = (part.lv[None] + np.arange(n)[:, None] * m).ravel()
    fs = np.concatenate([[0], (part.fs[1:][None] + np.arange(n)[:, None] * len(part.lv)).ravel()])
    p = Part(V, lv=lv, fs=fs, uv=np.tile(part.uv, (n, 1)), mi=np.tile(part.mi, n), mats=part.mats, smooth=np.tile(part.sm, n))
    b = part.at.get("tint", np.zeros((m, 3)))
    p.at["tint"] = np.tile(b, (n, 1)) + (RNG(seed).normal(0, tint, n).repeat(m)[:, None] if tint else 0)
    if W:
        p.w = {k: np.repeat(np.asarray(x), m) for k, x in W.items()}
    return p


def studs(o, c, B, part, lift=.05, label=None, tint=.05, turn=None, seed=0):
    """copies of a small part at places B (n, 3) on the shell of c: buttons, coins, teeth, tacks"""
    P, N = c.at(np.asarray(B).reshape(-1, 3), c.thick + lift * CM)
    p = copies(part, P, N, turn, o._from(c, P), tint, seed)
    o.layer(p, label or c.label + "_studs", None, False, grow=False)
    return p


def shellbutton(r=.75, mt="shell #ddd6c6", seg=8):
    return lathe([(r, 0), (r * .96, .30 * r), (r * .55, .22 * r), (0, .22 * r)], seg, mt, "x").scale(CM)


def coin(r=1.35, mt="oldbronze", t=.16, seg=12):
    """Chinese cash coin with a square hole"""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False) + np.pi / seg
    s = r * .30
    q = np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    ring_ = lambda k, x: np.stack([0 * a + x, k * np.cos(a), k * np.sin(a)], 1)
    sq = lambda x: np.stack([0 * a + x, s * np.cos(a) / q, s * np.sin(a) / q], 1)
    g = grid(np.array([ring_(r, 0), ring_(r, t * 1.1), ring_(r * .84, t * 1.1), ring_(r * .80, t * .75), sq(t * .75), sq(0)]), wrap=True, mat=mt)
    g = g if g.normals()[seg * 3:seg * 4, 0].sum() > 0 else g.flip()
    return g.scale(CM)


# ================================================================ Tlingit and their neighbours
def _vhem(o, zc, rise, side):
    """hem hanging lowest in the middle of the back, rising to the front edges"""
    def fn(P):
        a = np.abs((np.degrees(np.arctan2(P[:, 1], P[:, 0] - .2)) % 360) - 180) / (180 - side)
        return zc + rise * CM * np.clip(a, 0, 1.2) - P[:, 2]
    return fn


def chilkat(o, hem=3.7, rise=24, side=96, fringe_l=42, art="chilkat", swap=None, top=10.55, fur_="#8a6a48", seed=0, label="chilkat", **kw):
    """Chilkat blanket: five-sided robe of mountain-goat wool with crest figures in black, yellow and blue-green, its long fringe hanging from the pointed lower edge; fur_: strip of sea-otter fur along the upper edge"""
    zc = Z(hem)
    c = cape(o, label, stuff("twined #e2d9c0 art=%s" % art + (" swap=" + swap if swap else "")), zc, **{**dict(side=side, front=34, ease=2.5, flare=13, full=(1.03, 1.10), fabric="felt", thick=.5, h=.15, cuts=dict(hem=_vhem(o, zc, rise, side))), **kw})
    k = 115 / ((top - zc) / CM)
    flatten(o, c, "robe", side, top)
    for l in o.layers:
        if l["cloth"] is c:
            l["part"].at["flat"][:, 1] *= k
    for B in edges(c, "hem"):
        fringe(o, c, B, fringe_l, "strand #e4dcc6 rough=.8", gap=.75, w=.55, twist=.7, out=.10, seed=seed, vary=.10, seg=7)
        fringe(o, c, B, fringe_l * .85, "strand #d2c8ae rough=.8", gap=1.0, w=.5, twist=.9, out=.25, seed=seed + 1, seg=6)
    for B in edges(c, "front"):
        fringe(o, c, B, 7, "strand #e4dcc6 rough=.8", gap=.7, w=.5, twist=.5, out=.2, seed=seed + 2)
    if fur_:
        furroll(o, c.edge("neck", n=30)[0][1:-1], 2.4, 2.2, fur_, "#c8b48c", 1300, label=label + "_fur")
    return c


def chilkat_tunic(o, hem=5.0, sleeve=None, fringe_l=16, art="tunic", fur_="#4a3422", seed=0, label="tunic", **kw):
    """sleeveless (or short-sleeved) woven tunic with crest faces on breast and back"""
    c = o.top(label, stuff("twined #e2d9c0 art=" + art), "felt", dict(chest=3, waist=4, hip=4.5), hem, 5, 1, sleeve, (5, 6, 6), (9.7, 2), full=(1.03, 1.06, 1.06), slack=(1.0, 1.02), pins=("neck",), **{**dict(h=.15, thick=.5), **kw})
    flatten(o, c)
    if fringe_l:
        for B in edges(c, "hem"):
            fringe(o, c, B, fringe_l, "strand #e4dcc6 rough=.8", gap=.7, w=.5, twist=.7, out=.1, seed=seed)
    if fur_:
        for e in ("neck", "armhole", "cuff"):
            furedge(o, c, e, 1.8, fur_, None, .6, .4, .7)
    return c


def button_blanket(o, mt="blanket #1c2340", border="#a02421", crest="eagle", hem=3.9, side=98, buttons="shell #ddd6c6", rows=2, crest_buttons=True, top=10.5, swap=None, seed=0, label="blanket", **kw):
    """button blanket: dark trade blanket with a red border on three sides and the crest of the clan (eagle, whale or None) in red, all lined with mother-of-pearl buttons"""
    zc = Z(hem)
    w = 180 - side
    pos = lambda P: ((np.degrees(np.arctan2(P[:, 1], P[:, 0] - np.where(P[:, 2] > 9.5, .1, .25))) % 360) - 180) / w
    ar = [(lambda P: np.minimum(.80 - np.abs(pos(P)), 9.62 - P[:, 2]), stuff("stroud " + border))] if border else []
    c = cape(o, label, painted(mt, "crest_" + crest, .15, swap) if crest else stuff(mt), zc, areas=ar, **{**dict(side=side, front=34, ease=2.5, flare=13, full=(1.03, 1.12), fabric="wool", thick=.5, h=.15), **kw})
    flatten(o, c, "robe", side, top)
    k = 115 / ((top - zc) / CM)
    for l in o.layers:
        if l["cloth"] is c:
            l["part"].at["flat"][:, 1] *= k
    b = shellbutton(.72, buttons)
    z = np.arange(zc + .22, 9.55, 2.5 * CM)
    B = []
    for u in (.77, .95)[:rows] if border else ():
        for s in (1, -1):
            B.append(around(o, c, 180 + s * u * w, z))
    if border:
        B.append(around(o, c, 180 + np.linspace(-.76, .76, 34) * w, 9.56))
    if crest and crest_buttons:
        q = np.array(json.load(open(os.path.join(ART, "plains_crest_%s.json" % crest))))
        B.append(around(o, c, 180 + q[:, 0] / 60 * w, top - q[:, 1] / 115 * (top - zc)))
    if B:
        studs(o, c, np.concatenate([x.reshape(-1, 3) for x in B]), b, .04, label + "_buttons", .06)
    return c


def dance_tunic(o, mt="stroud #191d28", border="stroud #a02421", art="crest", collar="floral", pal="night", buttons="shell #ddd6c6", hem="seat", fringes=6, sleeve=.93, ease=4.0, swap="#1b1714>#d9d0bc", seed=0, label="tunic", **kw):
    """dancing shirt of dark trade cloth (Tlingit, 1870-1910): red borders with pearl buttons at hem and cuffs, beaded V collar, clan crest on the breast (art None: without), wool fringe"""
    zh = Z(hem)
    ar = []
    if border:
        rd = stuff(border)
        ar = [(lambda P: np.where(o.is_arm(P), 1, P[:, 2] - zh - .50), rd), (lambda P: np.where(o.is_arm(P), sleeve - .10 - o.limb_place(P, "arm")[0], 1), rd)]
    c = o.top(label, painted(mt, art, .12, swap) if art else stuff(mt), "wool", dict(chest=ease, waist=ease + .5, hip=ease + 1), hem, 6, .85, sleeve, (3.5, 4.5, 5), (9.6, 4), vents=[(90, "hip", 2), (-90, "hip", 2)], full=(1.04, 1.08, 1.08),
              slack=(1.01, 1.03), areas=ar, pins=("neck",), **{**dict(h=.145), **kw})
    if art:
        flatten(o, c)
    if collar:
        u = np.linspace(-1, 1, 70)
        for b in (False, True):
            strip(o, c, o.front(c, u * 13.5 * CM, (8.95 if not b else 9.5) + np.abs(u) ** 1.1 * (1.25 if not b else .75), b), collar, 6.5, pal, edge="red", seed=seed)
    b = shellbutton(.6, buttons)
    if border and buttons:
        g = np.concatenate([np.linspace(-78, 78, 24), np.linspace(102, 258, 24)])
        studs(o, c, around(o, c, g, zh + .50).reshape(-1, 3), b, .04, label + "_buttons", .06)
        for s in (1, -1):
            studs(o, c, np.array([o.on_arm(c, sleeve - .10, k, s) for k in range(0, 360, 36)]).reshape(-1, 3), b, .04, label + "_buttons", .06)
    if fringes:
        for i, B in enumerate(edges(c, "hem")):
            fringe(o, c, B, fringes, "strand " + tone(border or mt, .95), gap=.5, w=.36, seed=seed + i, label=label + "_fringe")
    return c


def moose_tunic(o, hide="hide #b18a58", hem="knee", sleeve=.52, bands="#8f2c1e", fringes=7, quill=("bands", "quill"), ease=3.5, art=None, seed=0, label="tunic", **kw):
    """long tunic of moose or caribou hide, closed at the sides, with ochre-painted seams, quilled bands and cut fringes (Athabaskan, Tlingit); under armour or alone"""
    zh = Z(hem)
    p = "%s:%.2f:%.2f,%s:%.2f:%.2f" % (bands, zh - 1, zh + .28, bands, zh + .42, zh + .52) if bands else None
    m = stuff(hide + (" paint=" + p if p else ""))
    if art:
        m = painted(hide + (" paint=" + p if p else ""), art)
    c = o.top(label, m, "suede", dict(chest=ease, waist=ease + 1, hip=ease + 1.5), hem, 7, .9, sleeve, (4, 5.5, 6), (9.6, 4), full=(1.04, 1.08, 1.08), slack=(1.0, 1.03), pins=("neck",), cuts=dict(cuff=ragged(o, sleeve, .5, seed)) if sleeve else None, **{**dict(h=.15), **kw})
    if art:
        flatten(o, c)
    if fringes:
        cutfringe(o, c, "hem", fringes, hide, seed)
        if sleeve:
            cutfringe(o, c, "cuff", fringes * .8, hide, seed)
    if quill:
        for b in (False, True):
            y = np.linspace(-15, 15, 40) * CM
            strip(o, c, o.front(c, y, 9.35 - .35 * np.cos(y / CM / 15 * 1.57), b), quill[0], 4.0, quill[1], "quill", seed=seed)
    return c


def hide_armour(o, hide="hide #9b7848", hem="thigh", art="crest", coins=True, layers=2, laces=True, ease=4.0, seed=0, label="armour", swap=None, **kw):
    """Tlingit war coat of two or three layers of moose or sea-lion hide, sleeveless, laced at the right side; painted with the clan's crest, Chinese coins sewn on in rows"""
    zh = Z(hem)
    m = painted(hide + " stain=.8", art, .8, swap) if art else stuff(hide)
    c = o.top(label, m, "hide", dict(chest=ease, waist=ease + .5, hip=ease + 1), hem, 6, 1, None, neck=(10.2, 3), vents=[(-90, 9.0, .8), (90, "thigh" if zh < 5 else "hip", 1.5)], full=(1.0, 1.0, 1.02), slack=(1.0, 1.0), pins=("neck",), shoulder=2.2, armhole=2.5, **{**dict(h=.15, thick=1.3), **kw})
    if art:
        flatten(o, c)
    for i in range(1, layers):                                  # the edge of the next layer below shows
        for e in ("hem", "armhole", "neck"):
            o.trim(c, e, stuff("hide " + tone(hide, .72 + .1 * i)), 1.0 + .5 * i, inset=0, thick=.25)
    for e in ("hem", "armhole"):
        for B in edges(c, e):
            o.lace(c, B + (0, 0, 2.6 * CM if e == "hem" else 0), "buckskin #d8c08e", .5, .2, label=label + "_trim")
    if coins:
        q = coin()
        B = []
        for b in (False, True):
            for z in np.arange(zh + .45, 8.0, .36) if art else np.arange(zh + .4, 10.0, .34):
                y = np.arange(-1.45, 1.46, .27) + (.135 if int(round(z / .36)) % 2 else 0)
                B.append(o.front(c, y, 0 * y + z, b))
        B = np.concatenate(B)
        studs(o, c, B, q, .05, label + "_coins", .10, seed=seed)
        studs(o, c, B, ball(.32, "buckskin #6a4a2c", 6).scale((.8, 1, 1)).scale(CM), .22, label + "_coins")
    if laces:
        for z in np.linspace(zh + .5, 8.7, 6):
            for d in (1, -1):
                B = np.stack([around(o, c, -90 + a, z + d * a * .010) for a in (-9, -5, 0, 5, 9)])
                o.lace(c, B, "buckskin #d8c08e", .55, .3, lift=.2, label=label + "_trim")
    return c


@kind("canvas")
def m_twine(name, c="#b79a68", seed=0, art=None, dirt=.3, **kw):
    """twined sinew or bark cord between slats: close rows; uv in units, u round the body; art: picture over a uv of 0-1 in its own map"""
    n = mat.Net(name)
    c0 = rgb(c)
    v = n.uv(1.0)
    row, cord = n.wave(4.2, v, "Y", .5), n.wave(3.6, v, "X", .3)
    col = n.mix(n.ramp(n.noise(1.4, 5, .6, seed=seed), .3, .7), shade(c0, .7), shade(c0, 1.15))
    if art:
        im = bpy.data.images.load(os.path.join(ART, "plains_%s.png" % art), check_existing=True)
        x, y, _ = xyz(n, n.attr("flat"))
        q, al = tex(n, im, vec(n, x, y), ext="EXTEND")
        col = n.mix(mul(n, al, n.ramp(n.noise(4.5, 6, .7, seed=seed), .25, .5, .55, 1)), col, q)
    col = n.mix(mul(n, n.ramp(row, .7, 1), .45), col, n.mix(1.0, col, (.3, .26, .2), "MULTIPLY"))
    col = common(n, col, c0, .2, dirt, seed)
    return n.finish(col, .85, 0, n.bump(n.math("ADD", mul(n, row, -.8), mul(n, cord, .4)), .7, .02), Specular_IOR_Level=.25)


def slat_armour(o, slats=30, z=(6.75, 10.02), rods=(62, 118), wood="oldwood #7f6140", cord="#b59a6c", panel=True, bands=(9.72, 7.05), straps="hide #8a6238", ease=1.2, skirt=None, seed=0, label="armour"):
    """rod-and-slat armour of the north-west coast: hardwood slats in front and behind, thin rods at the sides, bound with twined sinew; panel: painted middle; bands: heights of plain twining; straps over the shoulders"""
    z0, z1 = z
    a = np.linspace(-180, 180, slats, endpoint=False) + 180 / slats
    zs = np.linspace(z0, z1, 9)
    A = np.linspace(-180, 180, 120, endpoint=False)
    R = []
    for h in np.linspace(z0, 9.5, 8):
        P = o.spot(A, np.full(120, h))[0]
        R.append(hull2(P[:, :2]))
    R = np.array(R)
    c = R.mean((0, 1))
    r = np.linalg.norm(R - c, axis=2)
    th = np.degrees(np.arctan2(R[..., 1] - c[1], R[..., 0] - c[0]))
    r = np.array([np.interp(A, np.sort(t), q[np.argsort(t)], period=360) for t, q in zip(th, r)])
    top, low = r[4:].max(0) * .55 + r.max(0) * .45, r[:5].max(0)
    ring_ = lambda ang, h, lift=0.0: (lambda k, q: np.stack([c[0] + np.cos(np.radians(ang)) * q, c[1] + np.sin(np.radians(ang)) * q, np.broadcast_to(h, np.shape(ang)) + 0.0], -1))(0, (
        np.interp(ang, A, low, period=360) * (1 - step(np.broadcast_to(h, np.shape(ang)) + 0.0, z0, 9.0)) + np.interp(ang, A, top, period=360) * step(np.broadcast_to(h, np.shape(ang)) + 0.0, z0, 9.0) + (ease + lift) * CM) * (1 - .10 * step(np.broadcast_to(h, np.shape(ang)) + 0.0, 9.3, 10.1)))
    side = lambda x: step(np.abs(np.abs(x) - 90), 52, 26)       # lower under the arms
    ztop = lambda x: z1 - (z1 - 8.95) * side(x)
    q, rng = [], RNG(seed)
    n = np.linspace(0, 1, 9)
    for i, x in enumerate(a):
        w = 360 / slats
        rod = rods and rods[0] < abs(x) < rods[1]
        for j in range(3 if rod else 1):
            ang = x + ((j - 1) * w / 3 if rod else 0)
            hs = z0 + (ztop(ang) - z0) * n + rng.normal(0, .02)
            P = ring_(np.full(9, ang), hs)
            out = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0])
            t = np.array([-out[1], out[0], 0])
            hw = np.linalg.norm(ring_(np.array([ang + w / 2]), 8.0)[0] - ring_(np.array([ang - w / 2]), 8.0)[0]) / 2 * (.90 / (3.3 if rod else 1.04))
            if rod:
                p = tube(P, hw, 7, wood)
            else:
                u = np.array([-1, -.92, -.5, 0, .5, .92, 1, 0.0])
                d = np.array([.05, .62, .82, .90, .82, .62, .05, 0.0]) * .95 * CM
                e = np.interp(n, [0, .03, .97, 1], [.80, 1, 1, .80])
                V = P[:, None] + t * (u[None] * hw * e[:, None])[..., None] + out * (d[None] * np.interp(n, [0, .02, .98, 1], [.5, 1, 1, .5])[:, None])[..., None]
                p = grid(V, wrap=True, mat=wood, caps=True)
                p = p if volume(p) > 0 else p.flip()
            p.at["tint"] = np.repeat(np.full((len(p.v), 1), rng.normal(0, .09)), 3, 1)
            q.append(p)

    def twined(h0, h1, a0, a1, lift, art=None):
        ang, hh = np.linspace(a0, a1, int((a1 - a0) / 360 * slats * 8) + 1), np.linspace(h0, h1, max(4, int((h1 - h0) / .12)))
        over_ = .30 * np.abs(np.cos(np.pi * (ang - a[0]) / (360 / slats))) ** .6                 # follows the round of every slat
        G = np.stack([ring_(ang, h, .95 + lift + over_ - .35) for h in hh])
        full = a1 - a0 >= 360
        g = grid(G[:, :-1] if full else G, wrap=full, mat=stuff("twine %s%s" % (cord, " art=" + art if art else "")))
        g = g if (g.normals() * (g.v - (c[0], c[1], 8.4)) * (1, 1, 0)).sum() > 0 else g.flip()
        U, V_ = np.meshgrid(np.linspace(1, 0, len(ang)) if not full else np.linspace(0, 1, len(ang))[:-1], np.linspace(0, 1, len(hh)))
        g.at["flat"] = np.stack([1 - U.ravel(), V_.ravel(), 0 * U.ravel()], 1)
        return thicken(g, .25 * CM, 0)
    m = 28
    for h in bands:
        if h > 8.9:
            q += [twined(h - .20, h + .20, -m, m, .1), twined(h - .20, h + .20, 180 - m, 180 + m, .1)]
        else:
            q.append(twined(h - .16, h + .16, -180, 180, .1))
    if panel:
        q += [twined(7.75, 9.15, -58, 58, .15, "band"), twined(7.75, 8.75, 58, 302, .1)]
    else:
        q += [twined(8.5, 8.9, -180, 180, .1), twined(7.7, 8.0, -180, 180, .1)]
    p = join(q)
    p.w = dict(Ribcage=np.full(len(p.v), .60), Spine1=np.full(len(p.v), .40))
    o.layer(p, label, None, False, grow=p)
    if straps:
        for s in (1, -1):
            f, b = ring_(np.array([s * 24.0]), 9.85, 1.2)[0], ring_(np.array([180 - s * 24.0]), 9.85, 1.2)[0]
            o.lay([f + (.02, 0, -.35), f + (0, 0, .1), (.42, s * .72, 10.72), (-.02, s * .74, 10.98), (-.40, s * .72, 10.80), b + (0, 0, .1), b + (-.02, 0, -.35)], 5.5, stuff(straps), .6, label=label + "_straps", tight=16)
            t = tube(np.array([(0, -2.2, 0), (0, 0, .15), (0, 2.2, 0)]) * CM, np.array([.45, .6, .45]) * CM, 8, "bone #d9c9a2")
            t.w = dict(Ribcage=np.full(len(t.v), .6), Spine1=np.full(len(t.v), .4))
            o.layer(t.move(*(f + (.10, 0, -.22))), label + "_straps", None, False, grow=False)
    return p


@kind("linen")
def m_gut(name, c="#d8c598", band=6.0, seed=0, dirt=.2, **kw):
    """strips of seal gut sewn together: thin, glossy, wrinkled; band = cm of a strip"""
    n = mat.Net(name)
    c0 = rgb(c)
    x, y, z = xyz(n, n.uv(1.0))
    k = n.math("FRACT", n.math("DIVIDE", y, band * CM))
    seam = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", k, .5)), .44, .485)
    row = n.math("FLOOR", n.math("DIVIDE", y, band * CM))
    v = n.noise(1.7, 5, .6, vec=vec(n, mul(n, x, 1.0), mul(n, y, .35), mul(n, row, 3.7)))
    col = n.mix(n.ramp(v, .3, .72), shade(c0, .62), shade(c0, 1.18))
    cr = ridges(n, 3.0, .05, seed, 5, 1.5, vec(n, mul(n, x, .8), mul(n, y, 3.0), row))
    col = n.mix(mul(n, cr, .35), col, shade(c0, .45))
    col = n.mix(mul(n, seam, .8), col, (.10, .045, .025))
    col = common(n, col, c0, .1, dirt, seed)
    h = n.math("ADD", mul(n, cr, -.35), n.math("ADD", mul(n, seam, .5), mul(n, v, .8)))
    return n.finish(col, .30, 0, n.bump(h, .7, .05), Specular_IOR_Level=.5, Subsurface_Weight=.25, Subsurface_Scale=.06, Coat_Weight=.15, Coat_Roughness=.25)


def gut_parka(o, mt="gut #d6c293", hem="calf", hood=True, tufts=("#8f2a20", "#e6dcc4"), ease=5.0, sleeve=.97, edge="#6a2a1c", seed=0, label="parka", **kw):
    """waterproof overshirt of seal or bear gut (kamleika) with small tufts in the seams, for the sea and wet snow"""
    c = o.top(label, stuff(mt), "canvas", dict(chest=ease, waist=ease + 1, hip=ease + 1.5), hem, 8, .95, sleeve, (5, 5.5, 4), (9.2, 2), full=(1.08, 1.14, 1.10), slack=(1.02, 1.05), **{**dict(h=.145, thick=.16), **kw})
    if tufts:
        zh = Z(hem)
        for i, z in enumerate(np.arange(zh + .25, 9.6, 12 * CM)):
            B = around(o, c, np.linspace(-180, 180, 34, endpoint=False), z + 0 * np.linspace(0, 1, 34))
            P, N = c.at(B, c.thick)
            W = o._from(c, P)
            j = np.repeat(np.arange(len(P)), 5)
            fringe(o, None, None, 2.6, "strand " + tufts[i % len(tufts)], w=.16, sides=1, seg=2, on=(P[j], N[j], {b: x[j] for b, x in W.items()}), out=.5, jitter=.35, label=label + "_tufts", seed=i)
    if edge:
        for e in ("hem", "cuff", "neck"):
            o.trim(c, e, stuff("hide " + edge), 1.8, inset=0)
    if hood:
        hood_down(o, c, stuff(mt), .95)
    return c


def parka(o, mt="#8a6f4e", kind_="fur", hem="knee", trim_="#e6dfce", band="#2c2018", ruff="#6a5a46", length=1.8, n=6000, ease=4.5, sleeve=.97, seed=0, label="parka", **kw):
    """fur parka of the north, pulled over the head: caribou, squirrel or marmot, hem of white and dark bands, hood with a ruff lying on the back; kind_="cloth": canvas or blanket cover (mt = material text)"""
    fur_ = kind_ == "fur"
    zh = Z(hem)
    ar = []
    if trim_:
        ar = [(lambda P: np.where(o.is_arm(P), 1, np.abs(P[:, 2] - zh - .62) - .16), stuff("pelt " + trim_) if fur_ else stuff("stroud " + trim_))]
    c = o.top(label, stuff(("pelt " + mt) if mt[0] == "#" else mt), "felt", dict(chest=ease, waist=ease + 1, hip=ease + 1.5), hem, 8, .95, sleeve, (4.5, 5, 4.5), (9.2, 0), full=(1.03, 1.06, 1.08), slack=(1.0, 1.03), areas=ar, pins=("neck",), **{**dict(h=.155, thick=.9), **kw})
    if fur_:
        fur(o, c, length, n, mt, seed=seed, label=label + "_fur", lift=.25, w=.9)
    for e in ("hem", "cuff"):
        furedge(o, c, e, 3.4, band or mt, None, .5, .7, .4, label=label + "_fur")
    hood_down(o, c, stuff(("pelt " + mt) if mt[0] == "#" else mt), 1.0, fur_=ruff)
    return c


def cedar_cape(o, color="#8d6137", hem=9.0, rows=4, length=17, trim_="#3a281c", seed=0, label="cedar", **kw):
    """short cape of shredded yellow-cedar bark for rain, edged with fur; hangs over the shoulders"""
    c = o.top(label, stuff("twine " + color), "felt", dict(chest=3.5, rib=5), hem, 4, 1, .30, (4, 6, 7), (8, 0), full=(1.02, 1.03, 1.04), slack=(1, 1), pins=("neck",), **{**dict(h=.15, thick=.5), **kw})
    for i, t in enumerate(np.linspace(0, 1, rows)):
        for b in (False, True):
            y = np.linspace(-1.35, 1.35, 60)
            zz = 10.45 - t * (10.45 - Z(hem) - .1) - .10 * np.abs(y) ** 2
            fringe(o, c, o.front(c, y, zz, b), length * (.8 + .3 * t), "strand %s rough=.8" % tone(color, 1.15 - .12 * (i % 2)), gap=.45, w=.7, t=.08, sides=1, seg=5, out=.35, jitter=.16, vary=.35, seed=seed + i * 2 + b, label=label + "_bark")
        for s in (1, -1):
            for a in (60, 120):
                fringe(o, c, limb_line(o, c, .04 + t * .20, .05 + t * .20, (a - 40, a + 40), s, n=14), length * .8, "strand %s rough=.8" % color, gap=.4, w=.7, sides=1, seg=5, out=.4, jitter=.16, vary=.35, seed=seed + 20 + i, label=label + "_bark")
    if trim_:
        furedge(o, c, "neck", 2.2, trim_, None, .5, .3, .8, label=label + "_fur")
    return c


def cedar_ring(o, z=9.9, r=2.6, color="#8a4526", tassels=True, w=.95, label="cedar_ring"):
    """thick neck ring of twisted cedar bark dyed red, with hanging tassels"""
    P = loop(z, w, 1.45)
    o.cord(P, r, "rope " + color, closed=True, lift=.1, label=label)
    if tassels:
        for a in (-26, 26):
            p, n = (q.reshape(-1, 3) for q in o.spot(np.array([float(a)]), np.array([Z(z) + .25])))
            m = 40
            W = {b: np.full(m, float(x[0])) for b, x in o.weights(Part(np.repeat(p, 3, 0), [(0, 1, 2)]), smooth=0).w.items()}
            fringe(o, None, None, 22, "strand %s rough=.8" % color, w=.45, sides=1, on=(p + RNG(3).normal(0, .06, (m, 3)) + n * .2, np.repeat(n, m, 0), W), label=label)


def snowshoes(o=None, l=105, w=27, frame_="wood #8a6238", web="#d8c49a", z=8.7, spread=16, label="snowshoes", side=None):
    """pair of long snowshoes; with o: slung on the back (crossed), else a loose pair of Parts in cm (lying in the x-z plane, back on x = 0)"""
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    y, h = w / 2 * np.sin(t) * (1 - .30 * np.cos(t) * -1 * .6), l / 2 * -np.cos(t)
    y = w / 2 * np.sin(t) * np.interp(h / l * 2, [-1, -.4, .35, 1], [.45, .82, 1.0, .9])
    x = np.interp(h / l * 2, [.55, 1], [0, 8.0])
    F = np.stack([x, y, h], 1)
    q = [tube(F, .75, 8, frame_, closed=True, caps=False, ry=1.0), tube([(0, 0, -l / 2), (0, 0, -l * .66)], [.8, .45], 8, frame_)]
    wd = lambda v: np.interp(v, np.sort(h[:30]), y[:30][np.argsort(h[:30])])
    for v in (-.18 * l, .20 * l):
        b = wd(v)
        q.append(tube([(0, -b, v), (0, b, v)], .85, 8, frame_))
    for k in np.arange(-l, l, 3.4):                              # hexagonal webbing as two sets of slanting lines and one across
        for s in (1, -1):
            pts = [(yy, k + s * yy * 1.5) for yy in np.linspace(-w / 2, w / 2, 40)]
            ok = [(yy, v) for yy, v in pts if abs(v) < l / 2 - 1 and abs(yy) < wd(v) - .2]
            if len(ok) > 1:
                (a, b), (c, d) = ok[0], ok[-1]
                q.append(tube([(np.interp(b / l * 2, [.55, 1], [0, 8]), a, b), (np.interp((b + d) / l, [.55, 1], [0, 8]), (a + c) / 2, (b + d) / 2), (np.interp(d / l * 2, [.55, 1], [0, 8]), c, d)], .17, 4, "rope " + web, caps=False))
    for v in np.arange(-l / 2 + 4, l / 2 - 3, 3.4):
        b = wd(v)
        x_ = np.interp(v / l * 2, [.55, 1], [0, 8.0])
        q.append(tube([(x_, -b, v), (x_, b, v)], .15, 4, "rope " + web, caps=False))
    one = join(q)
    if o is None:
        return one
    P = o.core.near([[-3, 0, Z(z)]])[0][0]
    r = join([one.rot("x", spread).move(-1.0, 0, 6), one.rot("x", -spread).move(-3.2, 0, 6)]).rot("z", 180).scale(CM).move(P[0] - 1.6 * CM - .10, 0, Z(z))
    r.w = dict(Ribcage=np.full(len(r.v), .8), Spine1=np.full(len(r.v), .2))
    o.layer(r, label, None, False, grow=False)
    return r


def pack(o, w=36, h=48, d=22, kind_="basket", mt=None, roll="blanket #a5281f", straps="buckskin #8a6238", z=8.9, label="pack", seed=0):
    """load on the back: a spruce-root burden basket (basket), a hide-wrapped bundle (bundle) or a bentwood box (box), with a blanket roll on top and carrying straps"""
    P = o.core.near([[-3, 0, Z(z)]])[0][0]
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    f = lambda v, k=.6: np.sign(v) * np.abs(v) ** k
    q = []
    if kind_ == "basket":
        rows = [(.70, -.5), (.86, -.5), (.90, -.44), (.95, -.1), (1.0, .3), (1.03, .47), (1.05, .5), (.97, .5), (.93, .4)]
        V = np.array([[(-d / 2 - d / 2 * k * f(np.cos(t), .75), w / 2 * k * f(np.sin(t), .75), h * v) for t in a] for k, v in rows])
        g = grid(V, wrap=True, mat=stuff(mt or beads("steps", 24.0, 30.0, ("#b08a52", "#7a2f1e", "#2c2420", "#d8c08a", "#8a5a30", "#c9a868"), "quill", size=.5, lane=3)))
        q.append(g if (g.normals() * (g.v - (-d / 2, 0, 0)))[: 48 * 5].sum() > 0 else g.flip())
        q.append(tube(V[6], .7, 6, "wood #7a5630", closed=True, caps=False))
        load = lathe([(0, 0), (w * .40, 2), (w * .30, 9), (0, 12)], 20, "hide #7a5a38").scale((d / w * .95, 1, 1)).move(-d / 2, 0, h * .42)
        q.append(load)
    elif kind_ == "box":
        q.append(box(d, w, h, mt or "wood #7a4a28 planks=0", bevel=.8).move(-d / 2, 0, 0))
        q.append(box(d + 2, w + 2, 3.5, "wood #6a3f22", bevel=.8).move(-d / 2, 0, h / 2))
        for v in (-.3, .25):
            q.append(tube([(-d / 2 - (d / 2 + .5) * f(np.cos(t), .2), (w / 2 + .5) * f(np.sin(t), .2), h * v) for t in a], .55, 6, "rope #b89a6a", closed=True, caps=False))
    else:
        rng = RNG(seed)
        V = np.array([[(-d / 2 - d / 2 * k * f(np.cos(t), .7) * (1 + .05 * np.sin(3 * t + v * 4)), w / 2 * k * f(np.sin(t), .7) * (1 + .05 * np.sin(2 * t - v * 6)), h * v) for t in a] for k, v in ((.05, -.5), (.62, -.49), (.90, -.40), (.92, -.30), (1.0, -.1), (.93, .0), (1.0, .1), (.92, .28), (.90, .40), (.6, .49), (.05, .5))])
        g = grid(V, wrap=True, mat=stuff(mt or "hide #8a6a44"))
        q.append(g if (g.normals() * (g.v - (-d / 2, 0, 0))).sum() > 0 else g.flip())
        for v, k in ((-.30, .94), (0, .95), (.28, .94)):
            q.append(tube([(-d / 2 - (d / 2 * k + .3) * f(np.cos(t), .7), (w / 2 * k + .3) * f(np.sin(t), .7), h * v) for t in a], .6, 6, "rope #a88a5a", closed=True, caps=False))
    if roll:
        r = 7.0
        V = np.array([[(-d / 2 + k * r * np.cos(t), y, h / 2 + r * .8 + k * r * .85 * np.sin(t)) for t in a] for y, k in ((-w * .62, .15), (-w * .62, .9), (-w * .60, 1), (-w * .22, 1.02), (-w * .2, .93), (-w * .18, 1.02), (w * .18, 1.02), (w * .2, .93), (w * .22, 1.02), (w * .60, 1), (w * .62, .9), (w * .62, .15))])
        g = grid(V, wrap=True, mat=stuff(roll))
        q.append(g if (g.normals() * (g.v - (-d / 2, 0, h / 2 + r * .8)) * (1, 0, 1)).sum() > 0 else g.flip())
        for y in (-w * .2, w * .2):
            q.append(tube([(-d / 2 + r * .97 * np.cos(t), y, h / 2 + r * .8 + r * .83 * np.sin(t)) for t in a[::2]], .5, 6, "leather #3a2618", closed=True, caps=False))
    p = join(q).scale(CM).move(P[0] - .06, 0, Z(z))
    p.w = dict(Ribcage=np.full(len(p.v), .75), Spine1=np.full(len(p.v), .25))
    o.layer(p, label, None, False, grow=False)
    if straps:
        for s in (1, -1):
            o.lay([(P[0] - .10, s * .62, Z(z) + h * CM * .36), (-.30, s * .74, 10.86), (.08, s * .82, 10.98), (.70, s * .95, 10.2), (.75, s * 1.35, 9.3), (.2, s * 1.42, 8.75), (P[0] - .02, s * .95, Z(z) - h * CM * .36)], 3.2, stuff(straps), .4, label=label + "_straps")
    return p


# ================================================================ American frontier
def yoke(o, c, mt="buckskin #9c7444", depth=15, w=17.5, point=5, fringes=9, back=(False, True), welt=True, seed=0, lift=.1, gap=.6):
    """shaped piece over breast and back (depth cm below the shoulder, point: cm deeper in the middle; negative: at the sides) with a fringe along its lower edge"""
    for b in back:
        u = np.linspace(-1, 1, 41)
        zl = 10.35 - (depth + point * (np.cos(np.pi * u) * .5 + .5 if point > 0 else -np.abs(u))) * CM - .10 * np.abs(u) ** 2
        gapf = 0.0
        if not b:                                               # leaves the open front free
            E = c.edges("neck", None, n=.05, base=True)[0][0]
            zt = np.array([E[E[:, 0] > .1][np.abs(E[E[:, 0] > .1][:, 1] - x).argmin(), 2] if (E[:, 0] > .1).any() else 10.3 for x in u * w * CM])
        else:
            zt = 0 * u + 10.55 - .35 * np.abs(u)
        zt = np.clip(zt - .5 * CM, zl + .05, 10.6 - .55 * np.abs(u) ** 1.5)
        v = np.linspace(0, 1, 12)[:, None]
        B = o.front(c, np.repeat((u * w * CM)[None], 12, 0), zt * (1 - v) + zl * v, b)
        if not b and has(c, "front"):
            for k in (B[:, :20], B[:, 21:]):
                sheet(o, c, k[::-1], mt, lift, .25, c.label + "_yoke")
        else:
            sheet(o, c, B[::-1], mt, lift, .25, c.label + "_yoke")
        if welt:
            o.lace(c, B[-1], mt, .7, .2, lift=lift + .2, label=c.label + "_yoke")
        if fringes:
            fringe(o, c, even(B[-1], .3)[1:-1], fringes, "strand " + tone(mt, .97), gap=gap, seed=seed + b, label=c.label + "_fringe", out=.3)


def hunting_coat(o, mt="buckskin #9a7142", hem="thigh", front="pullover", cape_=22, capes=1, yoke_=None, fringes=8, seam=9, collar=4.0, fur_collar=None, belt_="leather #3d2717", lacing="buckskin #d2b27c", ease=3.6, sleeve=.97, arm=(3.6, 4, 3.4), flare=6, patches=0, beadstrips=None, seed=0, label="coat", **kw):
    """coat of the frontier: buckskin or linen. front: pullover (slit laced over the breast), wrap (open in front, crossed under the belt), open (hangs open) or closed; cape_: length of the shoulder cape (0: none), capes: number, one above the other;
    yoke_: depth of a sewn-on yoke instead; fringes: cm at hem and capes, seam: cm along the back seam of the sleeves; fur_collar: colour; patches: number of sewn-on patches; beadstrips: palette (Indian-made coat of the plains)"""
    hs = "strand " + tone(mt, .97)
    fr = dict(pullover=None, wrap=[("neck", .2), ("waist", .05), ("hip", .6), (hem, 3.5)], open=[("neck", 5), ("rib", 6), ("waist", 7), (hem, 10)], closed=[("neck", .12), ("waist", .06), (hem, 2)])[front]
    f = "suede" if mt.split()[0] in ("buckskin", "suede", "hide") else fab(mt, "linen")
    c = o.top(label, stuff(mt), f, dict(chest=ease, waist=ease + .5, hip=ease + 1.4), hem, flare, .7, sleeve, arm, (8.2, 17 if front == "pullover" else 6), front=fr, vents=[(90, "hip", 2), (-90, "hip", 2)] if front == "pullover" else [], full=(1.05, 1.12, 1.10), slack=(1.01, 1.05),
              cinch=("waist",) if belt_ and front != "open" else (), **{**dict(h=.14), **kw})
    tops = [c]
    for i in range(capes if cape_ else 0):                      # fringed capes over the shoulders
        l = cape_ * (1 - .32 * i)
        z = 10.45 - l * CM
        k = o.top(label + "_cape%d" % i, stuff(mt), f, dict(chest=ease + 2 + i, rib=ease + 3 + i), z, 4, 1, .16 + l * .0105, (ease + 1.5 + i, ease + 3.5 + i, ease + 5), (8.4, 9 if fr is None else 7), front=[("neck", 1.0), (z, 5)] if fr else None, full=(1.03, 1.05, 1.06), slack=(1, 1), pins=("neck",), h=.14)
        tops.append(k)
        if fringes:
            cutfringe(o, k, "hem", fringes * .8, mt, seed + i, gap=.55)
            cutfringe(o, k, "cuff", fringes * .8, mt, seed + 5 + i, gap=.55)
    if yoke_:
        yoke(o, c, mt, yoke_, fringes=fringes, seed=seed)
    if fringes:
        cutfringe(o, c, "hem", fringes, mt, seed)
        cutfringe(o, c, "cuff", fringes * .55, mt, seed)
    if seam:
        for s in (1, -1):
            fringe(o, c, limb_line(o, c, .16 if not cape_ else .30, sleeve - .05, 125, s, n=60), seam, hs, gap=.55, seed=seed + 3 + s, lean=(-.2, .12 * s, 0))
    if beadstrips:
        trims(o, c, "floral", beadstrips, "bead", 5.0, None, sleeve=sleeve, seed=seed)
    if fur_collar:
        fur_shawl(o, c, fur_collar, seed=seed)
    elif collar:
        o.collar(c, 3.0, collar + 2.5, stuff(mt), thick=.35, point=1.5, spread=.9, open_=1.5 if front == "pullover" else 0)
    if front == "pullover" and lacing:                          # thong laced through the slit
        z = np.linspace(9.05, 9.75, 5)
        for i in range(4):
            for d in (1, -1):
                y = np.linspace(-d, d, 7) * 2.0 * CM * (1 + .4 * i / 4)
                P = o.front(c, y, np.linspace(z[i], z[i + 1], 7))
                g = tube(np.array([p + np.array([.05, 0, 0]) for p in P]), .16 * CM, 5, stuff(lacing))
                hold(o, g, P.mean(0), label + "_lace")
    if patches:
        for j in range(patches):
            r = RNG(seed + j)
            y, z_, w = r.uniform(-13, 13), r.uniform(max(Z(hem) + .6, 6.6), 9.3), r.uniform(5, 9)
            g = o.front(c, np.linspace(y - w / 2, y + w / 2, 7)[None].repeat(6, 0) * CM + r.normal(0, .02, (6, 1)), np.linspace(z_ - w * CM * .45, z_ + w * CM * .45, 6)[:, None].repeat(7, 1) + r.normal(0, .015, (1, 7)), bool(j % 2))
            sheet(o, c, g, stuff(mt.split()[0] + " " + tone(mt, r.choice([.72, .85, 1.25]))), .1, .2, label + "_patch")
    if belt_ and front != "open":
        belted(o, "waist", 5, belt_, "brass")
    return c


def fur_shawl(o, c, color="#4a3626", w=9.0, length=3.2, n=2600, tip=None, seed=0):
    """broad fur collar lying on the shoulders of a coat"""
    p = o.collar(c, 3.0, w, stuff("pelt " + color), thick=.8, spread=.9, label=c.label + "_fur")
    fur(o, p, length, n, color, tip, label=c.label + "_fur", seed=seed, lift=.35, where=lambda B: 1.0 + 0 * B[:, 0])
    return p


def fur_coat(o, color="#3a271a", tip="#6b4c32", hem="shin", collar=True, length=3.4, n=11000, ease=4.5, buttons="horn #2a1d14", belt_=None, seed=0, label="furcoat", **kw):
    """heavy buffalo-hide coat with the hair outside, double-breasted with loops (hide hunters, teamsters, police in winter)"""
    c = o.top(label, stuff("pelt " + color), "felt", dict(chest=ease, waist=ease + 1, hip=ease + 1.5), hem, 8, .7, .97, (5, 5.5, 5), (8.6, 5), front=[("neck", .15), ("waist", .1), (hem, 5)], full=(1.02, 1.04, 1.06), slack=(1, 1.02), cinch=("waist",) if belt_ else (), pins=("neck",), **{**dict(h=.16, thick=1.0), **kw})
    L = lambda B: length * np.interp(B[:, 2], [2, 6, 10], [1.1, .9, 1.0])
    fur(o, c, L, n, color, tip, label=label + "_fur", clump=.7, curl=.10, lift=.40, seed=seed)
    for e in ("hem", "cuff", "front"):
        furedge(o, c, e, length, color, tip, .6, .7, .5, label=label + "_fur")
    if collar:
        fur_shawl(o, c, color, 11, length, 3000, tip)
    if buttons:
        for y in (4.5, -4.5):
            o.row(c, y, 9.3, 7.4, 4, buttons, 1.4, kind="flat")
    if belt_:
        belted(o, "waist", 6, belt_, "brass")
    return c


def shoulder_blanket(o, c, mt="blanket #8a2f2a", side=1, w=24, z=(7.2, 7.6), y=9.5, fringes=9, folds=3, seed=0, label="shoulder_blanket"):
    """folded serape or blanket carried over one shoulder (1 = left), hanging in front and behind over the coat c; z: heights of its two ends"""
    L = over(c, y * side, z[0], z[1], 90)
    G = line_band(o, c, L, w, 25)
    v = np.linspace(-.5, .5, 25)
    s = np.linspace(0, 1, len(G))
    sq = (1 - .52 * np.exp(-((s - .5) / .16) ** 2))              # gathered on the shoulder
    mid = G[:, 12:13]
    G = mid + (G - mid) * sq[:, None, None]
    P, N = c.at(G.reshape(-1, 3), c.thick + .4)
    P, N = P.reshape(G.shape), N.reshape(G.shape)
    a = .55 + .95 * (np.sin(v[None] * folds * 2 * np.pi + 1.6 * wave(s * 4, seed)[:, None]) * .5 + .5) * (.6 + .7 * (1 - sq)[:, None] * 2)
    V = P + N * (a * CM * 1.3)[..., None]
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, 12], axis=0), axis=1))])
    uv = np.stack(np.broadcast_arrays((v * w * CM)[None], u[:, None]), -1)
    g = grid(V, mat=stuff(mt), uv=uv)
    g = g if (g.normals() * N.reshape(-1, 3)).sum() > 0 else g.flip()
    g.w = o._from(c, P.reshape(-1, 3))
    p = thicken(g, 1.3 * CM, 0)
    o.layer(p, label, None, False, grow=False)
    if fringes:
        for k, d in ((0, 1), (-1, -2)):
            e = V[k]
            t = unit(V[k] - V[d])
            j = np.linspace(0, 24, int(w / .7))
            q = np.stack([np.interp(j, np.arange(25), e[:, i]) for i in range(3)], 1)
            W = {b: np.interp(j, np.arange(25), x.reshape(len(G), 25)[k]) for b, x in g.w.items()}
            fringe(o, None, None, fringes, "strand " + tone(mt, 1.05), w=.5, twist=.7, on=(q, np.repeat(N[k][12:13], len(j), 0), W), out=.05, label=label, seed=seed + k)
    return p


# ================================================================ paint on the body
@kind("silk")
def m_warpaint(name, c="#9a6243", hail=None, bolt=None, half=None, at=8.05, rings=None, seed=0, dirt=.1, size=1.0, **kw):
    """painted skin. hail: colour of round spots (Heyoka), bolt: colour of zigzag lightning down arms, breast and legs, half: colour of the whole lower body from height at, rings: colour of rings of dots"""
    n = mat.Net(name)
    c0 = rgb(c)
    r = n.attr("rest")
    x, y, z = xyz(n, r)
    a, b = n.noise(1.6, 4, .6, seed=seed), n.noise(16, 4, .7, seed=seed + 1)
    col = n.mix(n.ramp(a, .3, .7), shade(c0, .9), toward(shade(c0, 1.08), (c0[0] * 1.15, c0[1] * .92, c0[2] * .85), .5))
    col = n.mix(mul(n, n.ramp(b, .52, .78), .22), col, shade(c0, .72))
    col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .05, .6), .4), col, (c0[0] * .5, c0[1] * .3, c0[2] * .25))
    wet = n.ramp(n.noise(6, 6, .7, seed=seed + 3), .28, .5, .25, .95)
    if half:
        m = n.ramp(n.math("ADD", z, mul(n, n.math("SUBTRACT", n.noise(1.4, 3, .6, seed=seed), .5), .5)), at - .08, at + .08, 1, 0)
        col = n.mix(mul(n, m, mul(n, wet, .9)), col, rgb(half))
    if bolt:                                                    # zigzag: |tri(z) - side| on both arms, legs, breast
        tri = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", mul(n, z, 1.15)), .5))
        zig = n.math("MULTIPLY", n.math("SUBTRACT", tri, .25), .75)
        ay = n.math("ABSOLUTE", y)
        arm = n.math("SUBTRACT", ay, n.math("ADD", 2.02, mul(n, n.math("SUBTRACT", 10.6, z), .60)))
        leg = n.math("SUBTRACT", ay, n.math("ADD", .72, mul(n, n.math("SUBTRACT", 6.0, z), .09)))
        chest = n.math("SUBTRACT", ay, .62)
        fr = n.ramp(x, .15, .3)
        for q, lo, hi in ((arm, 6.9, 10.4), (leg, 1.0, 6.2), (chest, 8.3, 10.2)):
            d = n.math("ABSOLUTE", n.math("SUBTRACT", q, zig))
            m = mul(n, n.ramp(d, .055, .085, 1, 0), mul(n, n.ramp(z, lo, lo + .05), n.ramp(z, hi - .05, hi, 1, 0)))
            col = n.mix(mul(n, mul(n, m, fr), wet), col, rgb(bolt))
    if hail:
        v = n.voronoi(1.9 / size, feature="F1", rand=.55, seed=seed) if "seed" in inspect.signature(n.voronoi).parameters else n.voronoi(1.9 / size, feature="F1", rand=.55)
        m = n.ramp(n.math("ADD", v, mul(n, n.math("SUBTRACT", n.noise(9, 3, .6), .5), .06)), .20, .235, 1, 0)
        col = n.mix(mul(n, m, wet), col, rgb(hail))
    if rings:
        v = n.voronoi(1.25 / size, feature="F1", rand=.7)
        m = mul(n, n.ramp(v, .20, .23), n.ramp(v, .29, .32, 1, 0))
        col = n.mix(mul(n, m, wet), col, rgb(rings))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(b, .12, .02, n.bump(n.ramp(n.voronoi(30, feature="F1"), 0, .5), .12, .01))
    return n.finish(col, n.math("ADD", .50, mul(n, b, .16), clamp=True), 0, nm, Subsurface_Weight=.18, Subsurface_Radius=(1.0, .32, .16), Subsurface_Scale=.04, Specular_IOR_Level=.36)


def bodypaint(o, tone_="#9a6243", hail=None, bolt=None, half=None, rings=None, **kw):
    """painted body: hail (white spots), bolt (lightning), half (lower body one colour), rings. For a Soldier the paint is put on by s.done(), hands get it too"""
    t = "warpaint %s %s" % (next((x for x in getattr(getattr(o, "P", None), "skin", tone_).split() if x[0] == "#"), tone_), " ".join("%s=%s" % (k, v) for k, v in dict(hail=hail, bolt=bolt, half=half, rings=rings, **kw).items() if v is not None))
    if hasattr(o, "P"):
        o.P.skin = stuff(t)
    b = getattr(o, "o", o).b
    b.part = b.part.mat(stuff(t))
    return stuff(t)


# ================================================================ town clothes and small things
def town_suit(o, color="#25262b", vest_="#25262b", shirt="cotton #dcd8cc", tie="#1c1c22", hem="crotch", sash_=None, trousers=True, ease=2.2, seed=0, label="jacket", **kw):
    """dark suit of 1890-1920: sack jacket worn open over waistcoat, white shirt and tie. sash_: colour of a broad cloth sash with a border and fringe over the right shoulder (Alaska Native Brotherhood)"""
    w = lambda x: "wool " + x if x[0] == "#" else x
    if trousers:
        o.legs("trousers", w(color), ease={0: 2.2, .25: 2.8, .5: 2.6, .75: 2.8, 1: 3.0}, full=(1.05, 1.10))
    v = o.tight("vest", w(vest_), None, z=(7.35, 10.5), lift=1.0, thick=.3) if False else None
    s = o.top("vest", w(vest_), "wool", dict(chest=1.0, waist=.8, hip=1.2), 7.3, .5, .5, None, neck=(7.6, 17), full=(1, 1, 1), slack=(1, 1), h=.15, frames=20)
    sheet(o, s, o.front(s, np.linspace(-6, 6, 13)[None].repeat(16, 0) * CM, np.linspace(9.0, 10.7, 16)[:, None].repeat(13, 1)), shirt, -.5, .2, "shirtfront")
    o.neckcloth((10.95, 11.45), shirt, 0, .1, .25, label="collar")
    if tie:
        t = o.front(s, np.linspace(-1, 1, 7)[None] * (1.2 + 2.0 * np.linspace(0, 1, 14)[:, None]) * CM, np.repeat(np.linspace(10.72, 9.2, 14)[:, None], 7, 1))
        sheet(o, s, t[::-1], "silk " + tie if tie[0] == "#" else tie, .1, .3, "tie")
    o.row(s, 0, 9.05, 7.6, 5, "horn #1a1614", .75)
    c = o.top(label, w(color), "broadcloth", dict(chest=ease + .4, waist=ease + 1, hip=ease + 1.6), hem, 4, .5, .97, (2.6, 2.8, 2.6), (7.6, 7), front=[("neck", 3.2), ("rib", 6.5), ("waist", 7.5), (hem, 11)], full=(1.02, 1.07, 1.05), **{**dict(h=.13), **kw})
    o.collar(c, 2.6, 6.5, w(color), point=3.5, spread=1.0)
    for y in (9.5, -9.5):
        o.flat(c, y - 6, y + 6, 7.30, 7.62, c.part.mats[0], lift=.12, thick=.25)
    if sash_:
        sash_band(o, sash_, seed=seed)
    return c


def sash_band(o, color="#a3221f", border="#d9b23a", side=-1, w=11, low=70, z=7.1, fringes=9, seed=0, label="sash"):
    """broad cloth sash with a border from one shoulder to the other hip"""
    g = sling(o, side, low, z, w, "stroud " + color, label=label, trim_="wool " + border if border else None, thick=.3)
    if fringes:
        for i in (0, 1):
            o.hang(low + 5 * i, z, 24 + 5 * i, w * .62, "stroud " + color, folds=2, fringe=fringes, fringe_mat="wool " + (border or color), label=label, seed=seed + i)
    return g


def mirror_board(o, angle=16, z=9.75, cord="buckskin #8a6238", h=22, w=11, label="mirror"):
    """signal mirror in a carved board with brass tacks, on a thong round the neck"""
    P = [(0, .5), (.42, .5), (.5, .30), (.36, .12), (.5, -.08), (.5, -.42), (.36, -.5), (.12, -.5), (0, -.40), (-.12, -.5), (-.36, -.5), (-.5, -.42), (-.5, -.08), (-.36, .12), (-.5, .30), (-.42, .5)]
    q = [plate([(x * w, y * h) for x, y in P], 1.0, "wood #6a4526", bevel=.15, plane="yz").move(.5, 0, 0), box(.3, w * .56, h * .36, "silver #cfd6da rough=.06", bevel=.05).move(1.05, 0, -h * .23)]
    q += [ball(.42, "brass", 8).scale((.5, 1, 1)).move(1.0, x * w * .42, y) for x in (-1, 1) for y in np.linspace(-h * .42, h * .42, 7) if abs(y - h * .12) > 1.5]
    m = _seat(o, 0, z - .6, lift=.35)
    p, n = (x.reshape(3) for x in o.spot(np.array([float(angle)]), np.array([Z(z) - .6])))
    y = unit(np.cross((0, 0, 1.0), n))
    m[:3, :3], m[:3, 3] = np.stack([n, y, np.cross(n, y)], 1), p + n * .10
    hold(o, join(q).scale(CM).xf(m), p, label)
    t = p + n * .12 + (0, 0, h * .5 * CM)
    for s in (1, -1):
        o.cord(path(np.array([t, (t + (.55, s * .75, 10.1)) / 2, (.55, s * .72, 10.25), (-.05, s * .72, 10.95), (-.42, s * .30, 10.85)]), 40), .22, cord, lift=.05, label=label)


def tatters(o, c, n=3, colors=None, seed=0, w=(5, 10)):
    """patches sewn on a garment with big stitches: old and mended clothes"""
    r = RNG(seed + 77)
    B = c.part.at["base"]
    b = B[(np.abs(B[:, 1]) < 1.25)]
    lo, hi = b[:, 2].min() + .5, min(b[:, 2].max() - .9, 9.4)
    m = c.part.mats[0]
    for j in range(n):
        ww, hh = r.uniform(*w), r.uniform(*w)
        y, z_ = r.uniform(-11, 11), r.uniform(lo, max(lo + .1, hi))
        P = o.front(c, (np.linspace(y - ww / 2, y + ww / 2, 8)[None].repeat(7, 0) + r.normal(0, .3, (7, 1))) * CM, np.linspace(z_ - hh * CM / 2, z_ + hh * CM / 2, 7)[:, None].repeat(8, 1) + r.normal(0, .02, (1, 8)), bool(j % 2))
        if np.isnan(P).any() or np.ptp(P[..., 0]) > 1.0:
            continue
        k = colors[j % len(colors)] if colors else "cotton " + "#%02x%02x%02x" % tuple(int(x) for x in r.uniform(70, 170, 3))
        sheet(o, c, P, stuff(k), .1, .18, c.label + "_patch")
        E = np.concatenate([P[0], P[1:, -1], P[-1, ::-1][1:], P[::-1, 0][1:-1]])
        E = path(E, max(16, int((ww + hh) * 1.6)), True)
        mid = P.mean((0, 1))
        p, nn = c.at(E, c.thick + .32 * CM)
        q = [tube([a + unit(mid - a) * .5 * CM, a + b * .12 * CM, a - unit(mid - a) * .45 * CM], .07 * CM, 4, "cotton #d8d0bc", caps=False) for a, b in zip(p, nn)]
        g = join(q)
        W = o._from(c, p)
        g.w = {b: np.repeat(x, len(q[0].v)) for b, x in W.items()}
        o.layer(g, c.label + "_patch", None, False, grow=False)


# ================================================================ whole outfits by name
SETS = {}


def outfit(names_, who="lakota", hint="", shoes=("moccasin", None), person=None, build_="average"):
    """decorator for a set: fn(o, pick, **options) -> {name: Cloth}; pick(a, b, c ...) chooses by the seed, 0 = the first"""
    def put(fn):
        for i, n in enumerate(names_.split("|")):
            SETS[n.strip()] = dict(fn=fn, who=who, hint=hint, shoes=shoes, person=person or {}, build=build_, main=i == 0)
        return fn
    return put


def names(all_=False):
    return [n for n, s in SETS.items() if s["main"] or all_]


def find(name):
    n = name.lower().replace("'", "").replace(".", "").replace("á", "a").strip()
    if n in SETS:
        return SETS[n]
    k = [x for x in SETS if n in x or x in n]
    if not k:
        raise KeyError("no outfit '%s'; known: %s" % (name, ", ".join(names())))
    return SETS[k[0]]


def wear(o, name, seed=0, ragged=0.0, **kw):
    """dresses o (Outfit or Soldier) as one of names(); returns {name: Cloth}. seed: other colours, patterns and folds; ragged 0..1: dirt, wear, patches; other options: see the functions below"""
    global AGE
    import zlib
    n = [0]

    def pick(*a):
        n[0] += 1
        return a[0] if not seed else a[zlib.crc32(b"%d %d" % (seed, n[0])) % len(a)]
    AGE = ragged
    try:
        c = {k: v for k, v in (find(name)["fn"](o, pick, seed=seed, **kw) or {}).items() if v is not None}
        if ragged > .25:
            b = getattr(o, "o", o)
            for i, (k, v) in enumerate(c.items()):
                if "base" in v.part.at and k not in ("blanket", "robe", "skin"):
                    tatters(b, v, int(ragged * 4 + .5), seed=seed + i)
    finally:
        AGE = 0.0
    return c


AGE = 0.0
RED, NAVY = "stroud #8c1d1f", "stroud #1f2940"
CALICO = ("calico #8a2a2c pat=sprig c2=#e6dcc4 c3=#2a3a5a", "calico #d9d2be pat=stripe c2=#3a4a6a c3=#8a2a2c", "calico #33466b pat=dots c2=#e0dccd", "calico #c9b17a pat=check c2=#7a2f28 c3=#3a3a36", "calico #5b6a4c pat=plaid c2=#c9b98a c3=#2c2c30", "calico #d8cfb8 pat=pin c2=#7a3b3b")
HIDES = ("buckskin #cdb389", "buckskin #b9975f", "buckskin #d9c8a0", "buckskin #a9854f")


@outfit("wolf scout", "lakota", "headgear wolf_scout (the wolf's head); bow or carbine; face paint black and white")
def _(o, pick, seed=0, ride=False, **kw):
    a = leggings(o, pick(*HIDES[1:], "buckskin #8f6f43"), strip_=None, fringes=pick("hide", "twisted"), fringe_l=9, seed=seed)
    b = breechcloth(o, pick("buckskin #8a5f3a", NAVY, RED), 34 if ride else 48, 30 if ride else 50, ribbon=None, edge=None, fringes=8, seed=seed)
    w = wolf_skin(o, *pick(("#6f675b", "#b7ab95", "#2b2724"), ("#8a8175", "#cfc6b4", "#3a342e"), ("#5a4d40", "#a08a6a", "#241e1a")), seed=seed, **kw)
    necklace(o)
    return dict(leggings=a, breechcloth=b, skin=w)


@outfit("trade gun warrior|buffalo robe warrior", "lakota", "headgear eagle_feather; trade musket with brass tacks; powder horn")
def _(o, pick, seed=0, art="robe_sun", side=1, **kw):
    a = leggings(o, pick(*HIDES), strip_=pick("bands", "steps", None), kind="quill", pal="quill", fringes="hair", seed=seed)
    b = breechcloth(o, pick(RED, NAVY, "buckskin #b8986a"), seed=seed)
    breastplate(o, 26, z=10.05, medal=pick("silver", None))
    r = robe(o, "shoulder", side, art=pick(art, "robe_deeds", "robe_box"), hide=pick("#cdb68a", "#bfa273", "#d8c69c"), seed=seed, **kw)
    return dict(leggings=a, breechcloth=b, robe=r)


@outfit("lance bearer|shirt wearer", "lakota", "headgear eagle_feather or war_bonnet; feathered lance, painted hide shield")
def _(o, pick, seed=0, ride=False, **kw):
    a = leggings(o, pick(NAVY, RED, *HIDES[:2]), strip_=pick("bands", "steps"), kind="quill", pal=pick("quill", "whitequill"), fringes=pick("hair", None), seed=seed)
    b = breechcloth(o, pick(RED, NAVY), 30 if ride else 52, 26 if ride else 54, selvedge="#d8d0bc", seed=seed)
    c = war_shirt(o, pick(*HIDES[:3]), strips="bands", kind="quill", pal=pick("quill", "whitequill"), rosette=pick("quill", None, "red"), fringes=pick("hair", "hide", "ermine"), edge=None, bib_=pick("#8c1d1f", "#23304e"), seed=seed, **kw)
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("camp defender|camp man", "lakota", "headgear eagle_feather or loose hair; bow, club or old musket")
def _(o, pick, seed=0, vest_=True, **kw):
    a = leggings(o, pick(NAVY, HIDES[0], "stroud #7a1f22"), strip_=pick("lakota", "steps", "bars", None), pal=pick("lakota", "blue"), fringes=None, seed=seed)
    b = breechcloth(o, pick(RED, NAVY, "stroud #2f4a36"), 46, 46, seed=seed)
    c = trade_shirt(o, pick(*CALICO), ribbons=pick(None, ("#2f6f45", "#d8b23c")), seed=seed, **kw)
    v = vest(o, "wool #26262a", bead=pick(None, "lakota", "steps"), floral=None, seed=seed) if vest_ else None
    choker(o)
    return dict(leggings=a, breechcloth=b, shirt=c, vest=v)


@outfit("camp woman|plains woman", "lakota", "braids; knife, axe or old gun", person=dict(female=True, hair="braids"), build_="woman")
def _(o, pick, seed=0, style=None, **kw):
    s = style or pick("teeth", "beads", "red")
    if s == "beads":
        c = elk_dress(o, pick(*HIDES[:3]), yoke=(pick("steps", "lakota"), pick("blue", "lakota")), fringes=12, edge=None, belt_="leather #3a2618", seed=seed, **kw)
    else:
        c = elk_dress(o, NAVY if s == "teeth" else "stroud #7a1c20", edge="#a5231f" if s == "teeth" else "#d8b23c", seed=seed, **kw)
    choker(o, 3)
    a = leggings(o, "buckskin #c9b27a", (5.0, 5.0), strip_=None, fringes=None, flap=0, ties=False, ease=.8, seed=seed) if False else None
    return dict(dress=c)


@outfit("hunkpapa rifleman", "lakota", "one or two eagle feathers; Winchester; cartridge belt", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, pick(HIDES[0], NAVY, "stroud #7a1f22"), strip_=pick("lakota", "steps"), pal=pick("lakota", "blue"), fringes=pick("hide", None), seed=seed)
    b = breechcloth(o, pick(RED, NAVY), seed=seed)
    c = war_shirt(o, pick(*HIDES[:3]), strips=pick("lakota", "steps", "blocks"), pal=pick("lakota", "blue"), strip_w=8.0, fringes="hair", fringe_l=24, seed=seed, **kw)
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("akicita rider|plains horseman", "lakota", "headgear war_bonnet or roach; Winchester or lance; painted horse", person=dict(hair="braids"))
def _(o, pick, seed=0, ride=True, **kw):
    a = leggings(o, pick(*HIDES[:2], NAVY), strip_=pick("lakota", "steps", None), fringes="hide", seed=seed)
    b = breechcloth(o, pick(RED, NAVY, "stroud #3a5a3c"), 32 if ride else 54, 26 if ride else 56, seed=seed)
    breastplate(o, 30, medal=pick(None, "silver"), **kw)
    choker(o)
    armbands(o, style=pick("blocks", None), fringes=14)
    bandolier(o, pick(1, -1)) if pick(True, False) else otter(o)
    return dict(leggings=a, breechcloth=b)


@outfit("bonnet rider|red cloud|plains chief", "lakota", "headgear war_bonnet_trailer; lance or Winchester", person=dict(hair="braids"))
def _(o, pick, seed=0, ride=True, **kw):
    a = leggings(o, pick(HIDES[0], NAVY), strip_="lakota", pal=pick("lakota", "blue"), strip_w=7, fringes="hide", seed=seed)
    b = breechcloth(o, RED, 32 if ride else 56, 26 if ride else 58, seed=seed)
    u, l = pick(("#2f5a78", "#c9a13a"), ("#33607c", "#b98a34"), ("#c9a13a", "#5a7a5c"), ("#7f2a22", "#cdb389"))
    c = war_shirt(o, upper=u, lower=l, pal=pick("lakota", "blue"), seed=seed, **kw)
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("heyoka", "lakota", "hair loose, one feather or none; face paint: lightning", person=dict(hair="long"))
def _(o, pick, seed=0, ride=False, paint=None, **kw):
    bodypaint(o, **(paint or pick(dict(hail="#e6e2d6", bolt="#2c5a9a"), dict(hail="#e6e2d6", half="#2c2a2c"), dict(hail="#d8d2c0", bolt="#a5281f", half="#c9a13a"))))
    a = leggings(o, "buckskin #9a7a4c dirt=.6", strip_=None, fringes=pick("hide", "twisted"), length=pick(1.0, .82), seed=seed, bars=[("#e6e2d6", 1.3, 1.6), ("#2c5a9a", 2.2, 2.5), ("#e6e2d6", 3.1, 3.4)])
    b = breechcloth(o, pick("buckskin #a98352", NAVY), 30 if ride else 46, 28 if ride else 44, ribbon=None, edge=None, fringes=10, seed=seed, **kw)
    necklace(o, 9.6, .55, ("glass #2a5aa8", "bone #e6dabd"), .75)
    return dict(leggings=a, breechcloth=b)


@outfit("ghost dancer", "lakota", "hair loose with one eagle feather; Winchester held low; face paint: sun, moon", person=dict(hair="long"))
def _(o, pick, seed=0, cloth=None, **kw):
    m = cloth or pick("hide", "muslin", "muslin")
    a = leggings(o, pick(HIDES[0], NAVY, "stroud #7a1f22"), strip_=pick("lakota", None, "steps"), fringes="hide" if m == "hide" else None, seed=seed)
    b = breechcloth(o, pick(RED, NAVY), 40, 44, seed=seed)
    c = ghost_shirt(o, **{**(dict(mt=pick("buckskin #cfb58a", "buckskin #d8c49c"), art="ghost") if m == "hide" else dict(mt="muslin #ded5bd", art="ghostcloth", fringes=pick(True, False), feathers=True)), **kw}, seed=seed)
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("ghost dancer woman", "lakota", "hair loose with a feather", person=dict(female=True, hair="long"), build_="woman")
def _(o, pick, seed=0, **kw):
    c = ghost_shirt(o, "muslin #ded5bd", art="ghostcloth", z=2.3, fringes=True, feathers=False, seed=seed, **{**dict(label="dress"), **kw})
    return dict(dress=c)


@outfit("tribal police|agency police", "lakota", "slouch hat with a badge; carbine or revolver; belt", shoes=("ankle boot", None), person=dict(hair="short"))
def _(o, pick, seed=0, **kw):
    c = police_coat(o, trousers=pick("#5a6a86", "#3a3e4a", "#8a8472"), stripe=pick("#d8c89a", None), chevrons=pick("#d8c89a", None), badge=pick("silver", "brass"), seed=seed, **kw)
    o.neckcloth(folds=3, mat=pick("silk #8a2a2c", "silk #d8d0bc", "silk #2a3a5a"))
    return dict(coat=c)


@outfit("comanche scout|trail scout", "comanche", "braids with a feather; bow or lance; mirror for signals", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, pick("buckskin #b99a62", "buckskin #8fa07a"), strip_=None, fringes="twisted", fringe_l=16, heel=24, ease=.9, seed=seed)
    b = breechcloth(o, pick(NAVY, RED), 62, 62, edge=None, ribbon=("silk #a5281f",), seed=seed)
    r = robe(o, pick("hips", "shoulder"), out=pick("hide", "hair"), hem="knee", belt="leather #3a2618", seed=seed, **kw)
    mirror_board(o)
    return dict(leggings=a, breechcloth=b, robe=r)


@outfit("comanche warrior|fusil warrior", "comanche", "braids; trade musket, hide shield, powder horn", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, pick("buckskin #c9b27a", "buckskin #7f94a0", "buckskin #a9a05c"), strip_=None, fringes="twisted", fringe_l=20, heel=28, ease=.9, seed=seed)
    b = breechcloth(o, pick(NAVY, RED), 70, 72, edge=None, ribbon=("silk #a5281f", "silk #d8b23c"), seed=seed)
    c = comanche_shirt(o, pick("buckskin #c9b27a", "buckskin #d2bd8c"), pick("#7d8f5c", "#c9a13a", "#5f7f90", None), seed=seed, **kw)
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("comanche lancer|lance of the little ponies", "comanche", "braids or horned_bonnet; fourteen-foot lance, round shield", person=dict(hair="braids"))
def _(o, pick, seed=0, ride=False, **kw):
    a = leggings(o, pick("buckskin #c9b27a", NAVY, "buckskin #7f94a0"), strip_=pick(None, "bars"), pal="comanche", strip_w=2.4, fringes="twisted", fringe_l=20, heel=28, ease=.9, seed=seed)
    b = breechcloth(o, pick(NAVY, RED), 32 if ride else 72, 28 if ride else 74, edge=None, ribbon=("silk #a5281f", "silk #d8b23c"), seed=seed)
    breastplate(o, 34, cols=2, L=11.5, mid=1, **kw)
    armbands(o, w=3.4)
    hair_plates(o)
    return dict(leggings=a, breechcloth=b)


@outfit("rancheria guard|southern plains man", "comanche", "braids, kerchief; bow or carbine", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, pick(NAVY, "stroud #7a1f22", "buckskin #c9b27a"), strip_="bars", pal="comanche", strip_w=2.4, fringes=pick(None, "twisted"), seed=seed)
    b = breechcloth(o, pick(RED, "stroud #55602f", NAVY), 62, 50, edge=None, seed=seed)
    c = trade_shirt(o, pick("cotton #d9d2c0", *CALICO), seed=seed)
    v = vest(o, pick("wool #26262a", "velvet #4a2a4c", "wool #3a3428"), seed=seed)
    peace_medal(o, "silver", 4.2, 9.0)
    r = robe(o, "hips", mt=pick("blanket #8a2f2a bars=#1c2340:5.0:5.25", "blanket #d8d0ba bars=#1c2340:4.9:5.2", "blanket #2c3a5a"), hem="calf", seed=seed, **kw)
    return dict(leggings=a, breechcloth=b, shirt=c, vest=v, blanket=r)


@outfit("comanche rifleman|dismounted rifleman", "comanche", "long braids wrapped in otter; Winchester; cartridge belt", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, pick("buckskin #c9b27a", NAVY), strip_=None, fringes="twisted", fringe_l=16, heel=24, ease=1.0, seed=seed)
    b = breechcloth(o, pick(RED, NAVY), 64, 60, edge=None, ribbon=("silk #23407c", "silk #d8b23c"), seed=seed)
    c = trade_shirt(o, pick(CALICO[3], CALICO[4], CALICO[1], "cotton #d9d2c0"), seed=seed, **kw)
    otter(o)
    breastplate(o, 24, cols=2, L=8, z=9.95) if pick(True, False) else None
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("comanche raider", "comanche", "loose hair or braids, buffalo horns; bow, lance; shield", person=dict(hair="braids"))
def _(o, pick, seed=0, ride=True, paint=None, **kw):
    if paint is not False:
        bodypaint(o, **(paint or pick(dict(half="#2a2624", at=9.2), dict(rings="#a5281f"), dict(half="#8c2a1e", at=8.6))))
    a = leggings(o, pick("buckskin #c9b27a", "buckskin #7f94a0", "buckskin #a9a05c"), strip_=None, fringes="twisted", fringe_l=20, heel=26, ease=.8, seed=seed)
    b = breechcloth(o, pick(NAVY, RED), 32 if ride else 66, 26 if ride else 66, edge=None, ribbon=("silk #a5281f",), seed=seed, **kw)
    claws(o, n=18) if pick(True, False) else necklace(o)
    armbands(o, w=3.4)
    return dict(leggings=a, breechcloth=b)


@outfit("lord of the plains|sash wearer", "comanche", "headgear horned_bonnet; lance; silver on the bridle", person=dict(hair="braids"))
def _(o, pick, seed=0, ride=True, shirt=True, **kw):
    a = leggings(o, pick("stroud #23304e", "buckskin #7f94a0"), strip_="bars", pal="comanche", strip_w=2.6, fringes="twisted", fringe_l=20, heel=30, ease=1.0, seed=seed)
    b = breechcloth(o, pick(NAVY, "stroud #2f4a36"), 32 if ride else 74, 28 if ride else 74, edge=None, seed=seed)
    c = comanche_shirt(o, pick("buckskin #c9b27a", "buckskin #d2bd8c"), pick("#c9a13a", "#7d8f5c"), seed=seed) if shirt else None
    breastplate(o, 34, cols=2, L=11.5, mid=1) if not shirt else None
    trailing_sash(o, trail=0 if ride else 80, seed=seed, **kw)
    hair_plates(o)
    return dict(leggings=a, breechcloth=b, shirt=c)


@outfit("comanche hunter|wolf skin hunter", "comanche", "headgear wolf_scout; bow or old rifle", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, "buckskin #a98755", strip_=None, fringes="twisted", fringe_l=12, ease=.9, seed=seed)
    b = breechcloth(o, pick("buckskin #8a5f3a", NAVY), 44, 44, ribbon=None, edge=None, fringes=8, seed=seed)
    w = wolf_skin(o, *pick(("#8a7a62", "#cbbd9c", "#3a3028"), ("#6f675b", "#b7ab95", "#2b2724")), seed=seed, **kw)
    necklace(o, mats=("bone #e6dabd", "glass #a5281f"))
    return dict(leggings=a, breechcloth=b, skin=w)


@outfit("kiowa ally|kiowa warrior", "comanche", "headgear roach or braids; Winchester or lance", person=dict(hair="braids"))
def _(o, pick, seed=0, **kw):
    a = leggings(o, pick(NAVY, "stroud #3a5a3c", "buckskin #c9a94a"), strip_="bars", pal="kiowa", strip_w=2.6, fringes="twisted", heel=26, ease=1.0, seed=seed)
    b = breechcloth(o, pick(RED, "stroud #55602f", "stroud #3a2a5a"), 80, 76, edge=None, ribbon=("silk #d8b23c", "silk #2f6f45", "silk #e6dcc4"), seed=seed)
    c = trade_shirt(o, pick("cotton #c9a23a", "cotton #5a7a4c", "silk #6a2f5a"), seed=seed, **kw)
    v = vest(o, pick("velvet #4a2a5c", "wool #26262a"), floral=pick(None, "floral"), seed=seed)
    breastplate(o, 30, cols=2, L=11, mid=1)
    return dict(leggings=a, breechcloth=b, shirt=c, vest=v)


@outfit("lawton home guard|reservation rider", "comanche", "wide felt hat, boots; rifle; cartridge belt", shoes=("cowboy boot", None, dict(ease=(1.0, 1.4, 2.0))), person=dict(hair="short"))
def _(o, pick, seed=0, **kw):
    t = boot_trousers(o, pick("wool #3e3c3a", "cotton #5b6470", "cotton #6a5c44"), 34)
    c = trade_shirt(o, pick("cotton #cfc8b6", CALICO[5], "cotton #7f8c96", "cotton #8a7a5a"), tucked=True, collar=4.5, open_=4, seed=seed)
    v = vest(o, pick("wool #2c2a2c", "wool #4a4030", "leather #4a3020"), buttons="horn #1a1614", seed=seed, **kw)
    belted(o, "waist", 4.5, "leather #3d2717")
    o.neckcloth(folds=4, mat=pick("silk #8a2a2c", "silk #2a3a5a", "silk #b98a34"))
    return dict(trousers=t, shirt=c, vest=v)


@outfit("chilkat guide|chilkat trail guide|tlingit packer", "tlingit", "fur cap or spruce hat; long staff", shoes=("mukluk", None))
def _(o, pick, seed=0, coat=None, shoes_=True, load="basket", **kw):
    a = o.legs("trousers", pick("buckskin #a07a48", "wool #4a463e"), ease={0: 3, .3: 3, .5: 2.8, .8: 3, 1: 3}, tuck=.62)
    k = coat or pick("parka", "capote")
    c = parka(o, pick("#8a6f4e", "#6a5238"), seed=seed, **kw) if k == "parka" else capote(o, pick("blanket #dcd3bc", "blanket #7a2a26", "blanket #3a4a6a"), pick(("#1c2a55",), ("#111318",), ("#d8d0ba",)), seed=seed, **kw)
    if load:
        pack(o, kind_=load, seed=seed)
    if shoes_:
        snowshoes(o)
    return dict(trousers=a, coat=c)


@outfit("raven warrior|tlingit warrior", "tlingit", "headgear clan_helmet(animal='raven') with wooden collar; musket, double dagger")
def _(o, pick, seed=0, **kw):
    leg = leggings(o, "buckskin #a07a4c", (5.2, 5.6), strip_=None, fringes="hide", flap=0, ease=1.2, seed=seed)
    t = moose_tunic(o, pick("hide #c4a878", "hide #a98358"), hem=4.5, seed=seed)
    a = slat_armour(o, **{**dict(seed=seed), **kw})
    return dict(tunic=t, leggings=leg)


@outfit("coin armour warrior|hide armour warrior|kiksadi musketman", "tlingit", "headgear clan_helmet; musket, dagger tied to the wrist")
def _(o, pick, seed=0, coins=True, **kw):
    leg = leggings(o, "buckskin #a07a4c", (5.2, 5.6), strip_=None, fringes="hide", flap=0, ease=1.2, seed=seed)
    t = moose_tunic(o, pick("hide #c4a878", "hide #a98358"), hem=4.5, seed=seed)
    a = hide_armour(o, pick("hide #9b7848", "hide #7d5c38"), art=pick("crest", None), coins=coins, seed=seed, **kw)
    return dict(tunic=t, armour=a, leggings=leg)


@outfit("slat armour spearman", "tlingit", "headgear clan_helmet; spear, double dagger", shoes=(None, None))
def _(o, pick, seed=0, cape_=True, **kw):
    t = moose_tunic(o, pick("hide #d2bb8e", "hide #b99560"), hem="thigh", bands=pick("#8f2c1e", None), seed=seed)
    slat_armour(o, wood=pick("oldwood #7f6140", "oldwood #6a4c30", "oldwood #8d7450"), panel=pick(True, True, False), **{**dict(seed=seed), **kw})
    r = robe(o, "cape", out="hair", hair=pick("#5a4630", "#3a2a1c"), tip="#a08a64", length=2.8, hem="thigh", ease=6.5, side=104, seed=seed) if cape_ else None
    return dict(tunic=t, robe=r)


@outfit("clan house guard|button blanket guard", "tlingit", "headgear frontlet, cedar_hat or kerchief; musket or dagger", shoes=("moccasin", None))
def _(o, pick, seed=0, **kw):
    a = o.legs("trousers", pick("wool #2c2e36", "wool #4a4640"))
    c = trade_shirt(o, pick("cotton #cfc8b6", CALICO[5], CALICO[0]), seed=seed)
    b = button_blanket(o, pick("blanket #1c2340", "blanket #16181f"), crest=pick("eagle", "whale"), seed=seed, **kw)
    return dict(trousers=a, shirt=c, blanket=b)


@outfit("dance shirt|dancer|potlatch guard", "tlingit", "headgear frontlet, horned or feathered band; club, paddle or old musket", shoes=("moccasin", None))
def _(o, pick, seed=0, **kw):
    a = o.legs("trousers", pick("wool #3a3a40", "wool #4a4640", "cotton #5b5a4c"))
    c = dance_tunic(o, pick("stroud #191d28", "stroud #22242c", "stroud #5e1c1c"), art=pick("crest", None, "crest"), seed=seed, **kw)
    if pick(False, True):
        bandolier(o, 1, pal="night")
    return dict(trousers=a, tunic=c)


@outfit("chilkat chief|clan leader", "tlingit", "headgear frontlet or clan_helmet; dagger")
def _(o, pick, seed=0, tunic=True, **kw):
    a = leggings(o, "buckskin #c9b27a", strip_="bands", kind="quill", pal="quill", seed=seed)
    t = chilkat_tunic(o, seed=seed) if tunic else moose_tunic(o, seed=seed)
    c = chilkat(o, seed=seed, **kw)
    return dict(leggings=a, tunic=t, blanket=c)


@outfit("horse packer|chilkoot horse packer", "tlingit", "felt hat; rifle in the saddle", shoes=("cowboy boot", None, dict(ease=(1.0, 1.4, 2.0))))
def _(o, pick, seed=0, **kw):
    a = boot_trousers(o, pick("wool #4a463e", "cotton #5b5a4c"), 34)
    c = capote(o, pick("blanket #7a2a26", "blanket #3a4a6a", "blanket #dcd3bc"), pick(("#141519",), ("#d8d0ba",)), hem="seat", seed=seed, **kw)
    return dict(trousers=a, coat=c)


@outfit("interior raider|athabaskan", "tlingit", "fur cap or long hair; bow, musket")
def _(o, pick, seed=0, **kw):
    a = leggings(o, "buckskin #b18a58", strip_="bands", kind="quill", pal="quill", fringes="hide", flap=0, seed=seed)
    t = moose_tunic(o, pick("hide #b18a58", "hide #9a7446"), hem="thigh", sleeve=.93, seed=seed, **kw)
    r = robe(o, "cape", out="hair", hair="#6a5238", tip="#b09a74", length=2.8, hem="thigh", seed=seed)
    bandolier(o, 1, pal="night")
    return dict(leggings=a, tunic=t, robe=r)


@outfit("deer hunter|tlingit hunter", "tlingit", "headgear spruce_hat; rifle", shoes=("bare", None))
def _(o, pick, seed=0, coat=None, **kw):
    k = coat or pick("gut", "cedar")
    if k == "gut":
        a = o.legs("trousers", "wool #4a463e", length=.8)
        c = gut_parka(o, seed=seed, **kw)
    else:
        a = moose_tunic(o, "hide #a98358", hem="thigh", sleeve=.9, seed=seed)
        c = cedar_cape(o, seed=seed, **kw)
    return dict(under=a, coat=c)


@outfit("angoon volunteer|tlingit villager", "tlingit", "felt hat or kerchief; old musket or Winchester", shoes=("ankle boot", None))
def _(o, pick, seed=0, **kw):
    a = o.legs("trousers", pick("wool #3a3a40", "cotton #5b5a4c", "wool #4a4034"))
    c = trade_shirt(o, pick("wool #7a2a26", "cotton #8a8c90", CALICO[4], CALICO[1]), hem="hip", seed=seed)
    v = vest(o, pick("wool #22242c", "wool #3a3026"), floral=pick("night", None, "floral"), pal="night", edge="stroud #a5231f", seed=seed, **kw)
    return dict(trousers=a, shirt=c, vest=v)


@outfit("native brotherhood|alaska native brotherhood", "tlingit", "brotherhood cap or felt hat; none or rifle", shoes=("ankle boot", None), person=dict(hair="short"))
def _(o, pick, seed=0, **kw):
    return dict(jacket=town_suit(o, pick("#25262b", "#2c2a30", "#3a342c"), pick("#25262b", "#3a3a40"), sash_=pick("#a3221f", "#a3221f"), seed=seed, **kw))


@outfit("tlingit gunner|fort gun crew", "tlingit", "spruce_hat, clan_helmet or fur cap")
def _(o, pick, seed=0, **kw):
    a = o.legs("trousers", pick("buckskin #a07a48", "wool #3a3a40"))
    c = capote(o, pick("blanket #3a4a6a", "blanket #dcd3bc", "blanket #7a2a26"), pick(("#141519",), ("#1c2a55",)), hem="thigh", hood=pick(True, False), seed=seed, **kw)
    return dict(trousers=a, coat=c)


@outfit("mountain man|trapper", "american", "coonskin or fur cap, or wide felt hat; Hawken rifle; powder horn, knife", shoes=("moccasin", None), person=dict(beard="full"))
def _(o, pick, seed=0, **kw):
    m = pick("buckskin #9a7142 dirt=.55 grease=.6", "buckskin #7d5c38 dirt=.6 grease=.6", "buckskin #b08a55 dirt=.45 grease=.5")
    a = leggings(o, m, strip_=None, fringes="hide", fringe_l=9, flap=3, ease=2.6, seed=seed)
    d = breechcloth(o, m, 30, 30, ribbon=None, edge=None, belt=None, seed=seed) if False else o.legs("breeches", stuff(m), length=.35, ease={0: 2, .35: 1.0})
    c = hunting_coat(o, m, cape_=pick(20, 24, 0), yoke_=None, seed=seed, **kw)
    return dict(leggings=a, coat=c)


@outfit("coureur des bois|voyageur|canadien", "french", "red wool cap or fur cap; trade gun, paddle; powder horn, knife", shoes=("moccasin", "#8a6238"), person=dict(beard="stubble"))
def _(o, pick, seed=0, **kw):
    a = o.legs("breeches", pick("wool #4a4438", "buckskin #a07a48", "wool #3a4450"), length=.62, ease={0: 2.4, .3: 2.6, .62: 1.2})
    leggings(o, pick("wool #7d7460", "stroud #7a2420", "buckskin #a98352"), (4.2, 4.5), strip_=None, fringes=None, flap=2.5, ties=False, ease=1.2, garter="wool #a5231f", seed=seed)
    c = capote(o, pick("blanket #b9ae96", "blanket #8d8878", "blanket #5a6470"), pick(("#2a3850",), ("#7a2420",), ()), hem="thigh", sash_=pick("wool #9a2a22", "wool #7a2a30", "wool #2f4468"), seed=seed, **kw)
    return dict(breeches=a, coat=c)


@outfit("jim bridger|frontier guide", "american", "wide felt hat; rifle", shoes=("riding boot", None, dict(ease=(1.0, 1.4, 1.8), polish=.35)), person=dict(beard="full"))
def _(o, pick, seed=0, **kw):
    a = boot_trousers(o, pick("buckskin #8a6640", "wool #4a463e"), 41)
    s = trade_shirt(o, pick("wool #3a3634", "wool #6a2a26"), tucked=True, open_=3, buttons="bone", seed=seed)
    belted(o, "waist", 5.5, "leather #3d2717")
    c = hunting_coat(o, "buckskin #a67c4a dirt=.4", "thigh", "open", cape_=0, yoke_=16, fur_collar=pick("#3a281c", "#6a4e34"), belt_=None, seam=11, seed=seed, **kw)
    return dict(trousers=a, shirt=s, coat=c)


@outfit("fringed scout|army scout", "american", "wide felt hat, long hair; rifle or carbine", shoes=("riding boot", None, dict(ease=(1.0, 1.4, 1.8), polish=.35)), person=dict(hair="long", beard="moustache"))
def _(o, pick, seed=0, **kw):
    a = boot_trousers(o, pick("wool #5a6a86", "buckskin #b08a55"), 41)
    s = trade_shirt(o, pick("wool #7a2a26", "wool #2a3a5a"), tucked=True, open_=3, seed=seed)
    c = hunting_coat(o, "buckskin #bb965c", "thigh", "open", cape_=0, yoke_=16, belt_=None, seam=13, fringes=11, beadstrips=pick("floral", None, "lakota"), seed=seed, **kw)
    o.neckcloth(folds=4, mat=pick("silk #8a2a2c", "silk #2a3a5a"))
    return dict(trousers=a, shirt=s, coat=c)


@outfit("texas ranger", "american", "wide felt hat; Colt revolvers, Winchester; cartridge belt", shoes=("cowboy boot", None, dict(ease=(1.0, 1.4, 2.0))), person=dict(beard="moustache"))
def _(o, pick, seed=0, blanket=True, **kw):
    a = boot_trousers(o, pick("cotton #b8a986", "wool #5a544a", "cotton #6f6a5c"), 34)
    s = trade_shirt(o, pick("cotton #cfc8b6", CALICO[5], "wool #6a2a26", CALICO[1]), tucked=True, collar=4.5, open_=3, seed=seed)
    k = pick("jacket", "vest", "jacket")
    if k == "jacket":
        c = o.top("jacket", pick("wool #5b5244", "canvas #8a7a5a", "wool #3a3a40"), "wool", dict(chest=2.4, waist=3, hip=3.5), "hip", 3, .5, .97, (2.8, 3, 2.6), (7.6, 5), front=[("neck", 1.0), ("rib", 2.4), ("waist", 4), ("hip", 8)], full=(1.03, 1.08, 1.05), h=.13)
        o.collar(c, 2.6, 5.5, point=2, spread=.9)
        o.row(c, 3.4, 9.6, 7.9, 4, "horn #1a1614", .9)
    else:
        c = vest(o, pick("wool #2c2a2c", "leather #5a3a24"), buttons="horn #1a1614", seed=seed)
    belted(o, 7.9, 6, "leather #4a2f1c")
    o.neckcloth(folds=4, mat=pick("silk #8a2a2c", "silk #2a3a5a", "cotton #c9b98a"))
    if blanket:
        shoulder_blanket(o, c, pick("blanket #8a2f2a", "blanket #6a5a44"), pick(1, -1), seed=seed, **kw)
    return dict(trousers=a, shirt=s, coat=c)


@outfit("morgans rifleman|hunting shirt rifleman", "american", "round felt hat or fur cap; long rifle; powder horn, tomahawk", shoes=("moccasin", None))
def _(o, pick, seed=0, **kw):
    a = o.legs("breeches", pick("linen #b8a986", "buckskin #a07a48"), length=.60, ease={0: 2.5, .3: 2.6, .6: 1.4})
    g = o.legs("gaiters", pick("wool #3f4a36", "wool #4a3a2c", "linen #a99a78"), waist=4.2, length=.95, ease={0: 1, .5: .8, 1: 1.2}) if False else None
    leggings(o, pick("wool #3f4a36", "wool #4a3a2c", "linen #a99a78"), (4.1, 4.3), strip_=None, fringes=None, flap=2, ties=False, ease=1.0, garter="leather #3d2717", seed=seed)
    c = hunting_coat(o, pick("linen #c9b78f", "linen #8f7a55", "linen #5c5a48", "linen #6a4a36"), "thigh", "wrap", cape_=24, capes=pick(1, 2), fringes=5, seam=0, collar=3.5, seed=seed, **kw)
    return dict(breeches=a, shirt=c)


@outfit("buffalo hunter|hide hunter", "american", "wide felt hat or fur cap; Sharps rifle on crossed sticks; cartridge belt", shoes=("riding boot", None, dict(ease=(1.0, 1.4, 1.8), polish=.35)), person=dict(beard="full"))
def _(o, pick, seed=0, **kw):
    a = boot_trousers(o, pick("canvas #7a6a4c dirt=.6", "wool #4a463e dirt=.5"), 41)
    c = fur_coat(o, *pick(("#3a271a", "#6b4c32"), ("#2a1c14", "#54402c")), hem=pick("calf", "knee"), belt_="leather #3d2717", seed=seed, **kw)
    return dict(trousers=a, coat=c)


# set: (fights, hat, options of the hat, right hand, left hand, things at the belt)
KIT = {
    "wolf scout": ("bow", "wolf_scout", {}, None, "plains_bow", ("knife_sheath",)),
    "trade gun warrior": ("hunter", "eagle_feather", {}, "trade gun", None, ()),
    "lance bearer": ("spear", "eagle_feathers", {}, "lakota_lance", None, ()),
    "camp defender": ("musket", "eagle_feather", {}, "trade gun", None, ("knife_sheath",)),
    "camp woman": ("axe", None, {}, "hatchet", None, ("knife_sheath",)),
    "hunkpapa rifleman": ("hunter", "eagle_feathers", {}, "winchester 1873", None, ("cartridge_belt",)),
    "akicita rider": ("rider", "war_bonnet", {}, "winchester 1866", None, ("knife_sheath",)),
    "bonnet rider": ("lancer", "war_bonnet_rider", {}, "lakota_lance", None, ()),
    "heyoka": ("hunter", "feather_slant", {}, "winchester 1866", None, ()),
    "ghost dancer": ("hunter", "eagle_feather", {}, "winchester 1873", None, ()),
    "ghost dancer woman": ("staff", "eagle_feather", {}, None, None, ()),
    "tribal police": ("rifle", "slouch hat", {}, "winchester carbine", None, ("cartridge_belt",)),
    "comanche scout": ("bow", None, {}, None, "plains_bow", ()),
    "comanche warrior": ("musket", None, {}, "trade gun", None, ("knife_sheath",)),
    "comanche lancer": ("spear_shield", "eagle_feather", {}, "comanche_lance", "comanche_shield", ()),
    "rancheria guard": ("bow", None, {}, None, "plains_bow", ()),
    "comanche rifleman": ("hunter", "eagle_feather", {}, "winchester 1873", None, ("cartridge_belt",)),
    "comanche raider": ("horse_bow", "buffalo_horns", {}, None, "plains_bow", ()),
    "lord of the plains": ("lancer", "horned_bonnet", {}, "comanche_lance", None, ()),
    "comanche hunter": ("hunter", "wolf_scout", {}, "sharps carbine", None, ("knife_sheath",)),
    "kiowa ally": ("hunter", "roach", {}, "winchester 1873", None, ("cartridge_belt",)),
    "lawton home guard": ("rifle", "campaign hat", {}, "trapdoor springfield", None, ()),
    "chilkat guide": ("staff", "fur_cap", {}, None, None, ()),
    "raven warrior": ("musket", "clan_helmet", dict(animal="raven"), "trade gun", None, ()),
    "coin armour warrior": ("musket", "clan_helmet", dict(animal="bear"), "trade gun", None, ()),
    "slat armour spearman": ("spear", "clan_helmet", dict(animal="wolf"), "tlingit_spear", None, ()),
    "clan house guard": ("musket", "spruce_hat", {}, "trade gun", None, ()),
    "dance shirt": ("musket", "frontlet", {}, "percussion musket", None, ()),
    "chilkat chief": ("staff", "frontlet", {}, None, None, ()),
    "horse packer": ("rider", "slouch hat", {}, "winchester carbine", None, ()),
    "interior raider": ("musket", "fur_cap", {}, "trade gun", None, ("knife_sheath",)),
    "deer hunter": ("hunter", "spruce_hat", {}, "winchester 1873", None, ()),
    "angoon volunteer": ("musket", "slouch hat", {}, "percussion musket", None, ()),
    "native brotherhood": ("rifle", "bowler", {}, "winchester 1873", None, ()),
    "tlingit gunner": ("crew_left", "spruce_hat", {}, None, None, ()),
    "mountain man": ("hunter", "coonskin", {}, "hawken", None, ("knife_sheath",)),
    "jim bridger": ("hunter", "felt hat", {}, "hawken", None, ("knife_sheath",)),
    "fringed scout": ("hunter", "slouch hat", {}, "winchester 1873", None, ("cartridge_belt",)),
    "texas ranger": ("hunter", "slouch hat", {}, "winchester 1873", None, ("cartridge_belt",)),
    "morgans rifleman": ("hunter", "round hat", {}, "kentucky", None, ("knife_sheath",)),
    "buffalo hunter": ("hunter", "fur_cap", {}, "sharps carbine", None, ("cartridge_belt",)),
    "coureur des bois": ("hunter", "fur_cap", {}, "trade gun", None, ("knife_sheath",)),
}


def kit(name):
    """(fights, hat, options, right hand, left hand, belt things) that suit a set"""
    s = find(name)
    main = next(n for n, x in SETS.items() if x["fn"] is s["fn"] and x["main"])
    return KIT.get(main, ("hunter", None, {}, None, None, ()))


def man(name, fights=None, seed=0, who=None, ragged=0.0, options=None, arms=False, **person):
    """a Soldier (kit/soldier.py) with face, body, clothes and shoes of a set, then add what is missing and s.done().
    fights: a word of moves.py (None: what suits the set, see KIT); arms=True: also the usual hat, weapon and knife or cartridges; options: dict for the set; person: at= turn= variant= age= build= paint= ..."""
    from .soldier import Soldier
    S, K = find(name), kit(name)
    P = {**dict(age=30), **S["person"], **person}
    w = who or dict(lakota="Sioux", comanche="Comanche", tlingit="Tlingit", american="American", french="French")[S["who"]]
    s = Soldier(name, fights or K[0], w, P.pop("build", S["build"]), variant=P.pop("variant", seed), **P)
    s.cloths = wear(s, name, seed, ragged, **(options or {}))
    k = S["shoes"] if S["shoes"][0] else ("bare",)
    s.shoes(*k[:2], **(k[2] if len(k) > 2 else {}))
    if arms:
        for t in K[5]:
            globals()[t](s)
        if K[1]:
            s.hat(K[1], **K[2])
        for h, m in (("R", K[3]), ("L", K[4])):
            if m:
                s.weapon(m, hand=h)
    return s


def steady(w):
    """arm bones move only sleeves, not the cloth and belts of the trunk that lie beside a wide sleeve"""
    if w is None or "weights" in vars(w) or not hasattr(w, "weights"):
        return w
    own, body_, own_top = w.weights, w.b, w.top
    bare = [False]

    def top(label="shirt", mat="linen #d8cfb8", fabric=None, ease=None, hem="hip", flare=0.0, straight=.3, sleeve=.97, *a, **k):
        bare[0] = sleeve is None
        try:
            return own_top(label, mat, fabric, ease, hem, flare, straight, sleeve, *a, **k)
        finally:
            bare[0] = False

    def weights(part, at=None, smooth=3, rigid=False):
        p = own(part, at, smooth, rigid)
        if rigid or not p.w:
            return p
        P = np.asarray(part.v if at is None else at, float)
        z = P[:, 2]
        k = step(z, 10.3, 9.7) if bare[0] else step(z, 9.5, 8.9) * (1 - step(body_.arm(P), .35, .65))
        if k.max() < .01:
            return p
        rib, low = step(z, 8.5, 9.3), step(z, 8.2, 7.3)
        for b in [b for b in p.w if b[1:] in ("Arm", "Forearm", "Hand", "Shoulder") or "Twist" in b or "Finger" in b]:
            x = np.broadcast_to(p.w[b], z.shape) * k
            p.w[b] = p.w[b] - x
            for n, f in (("Ribcage", rib), ("Pelvis", low), ("Spine1", (1 - rib) * (1 - low))):
                p.w[n] = p.w.get(n, 0) + x * f
        return p
    w.weights, w.top = weights, top
    return w


# a Soldier may be given everywhere instead of its Outfit
def _open(f):
    @functools.wraps(f)
    def g(o=None, *a, **k):
        o = o.o if "o" in getattr(o, "__dict__", {}) else o
        return f(steady(o) if hasattr(o, "layers") else o, *a, **k)
    return g


for _k, _f in list(globals().items()):
    if inspect.isfunction(_f) and _f.__module__ == __name__ and _k not in ("bodypaint", "wear", "outfit") and next(iter(inspect.signature(_f).parameters), "") == "o":
        globals()[_k] = _open(_f)
