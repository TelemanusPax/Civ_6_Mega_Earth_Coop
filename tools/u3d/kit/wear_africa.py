"""Clothes of Africa south of the Sahara and of Ethiopia, 1500-1960: Sokoto, Ashanti, Ethiopia, Lunda, Zulu. See GUIDE_africa.md.
o = Outfit(Body()); skin(o, "zulu"); umutsha(o); amashoba(o); o.dress(f)        single garments: each call returns its Cloth (or Part)
wear(o, "asafo musketeer")                                                        a whole man; names() lists them
Lengths and widths in cm, heights as names or units (garment.HEIGHTS), angles in degrees round the body (0 front, 90 left): as in garment.py.
Materials: every text of mat.py, those of kit/textile.py, and the kinds of this file (KINDS_HERE), e.g. "kente gold", "fugu blue", "leopard", "cow #201612 patch=#e8e0d0"."""
import functools, math
import numpy as np
import bpy
from mathutils.kdtree import KDTree
from . import mat
from .core import *
from .skin import neighbours, spread, step
from .sdf import smin, smax
from .drape import Cloth, FABRIC
from .garment import Z, lin, thicken, hull2
from .mat import rgb, shade, toward


def RNG(seed=0):
    return np.random.default_rng(abs(int(seed)))


DOWN = np.array([0, 0, -1.0])
TONES = dict(hausa="#5a3a27", fulani="#7a5238", ashanti="#4b2f20", ethiopia="#6d4830", oromo="#5f3e2a", lunda="#4a2d1e", kongo="#45291b", zulu="#543524", swahili="#59392a", dark="#3a2419", light="#8a6044")
WHITE, NATURAL, INDIGO, RED, GREEN, GOLDY = "cotton #e6dfcf", "cotton #d3c5a6", "indigo", "cotton #94251f", "cotton #2f6a3c", "cotton #c8962e"


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def wob(x, seed=0, n=5, lo=.4, hi=2.6):
    """soft random waves of x, about -1..1"""
    r = RNG(seed)
    k, p, a = r.uniform(lo, hi, n), r.uniform(0, 6.28, n), r.uniform(.5, 1, n)
    return sum(a[i] * np.sin(k[i] * np.asarray(x, float) + p[i]) for i in range(n)) / a.sum() * 1.3


def skin(o, tone="ashanti"):
    """colour of the body: a name from TONES or a colour. The heads and hands need the same"""
    c = TONES.get(tone, tone)
    o.b.part = o.b.part.mat("skin " + c)
    return c


# ================================================================ a small drawing board for patterns
def sc(c):
    return np.array([int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])


class Ink:
    """w x h cm with px dots per cm, y up; what leaves on one side comes in on the other. bg None: transparent"""

    def __init__(self, w, h, bg=None, px=12):
        self.w, self.h, self.px = w, h, px
        self.W, self.H = int(round(w * px)), int(round(h * px))
        self.a = np.zeros((self.H, self.W, 4), np.float32)
        if bg:
            self.a[..., :3], self.a[..., 3] = sc(bg), 1

    def lay(self, x0, y0, x1, y1, fn, c, f=None):
        """fn(X, Y) = distance to the border in cm, > 0 inside; f(X, Y) = brightness"""
        p = self.px
        i, j = np.arange(int(np.floor(y0 * p)) - 1, int(np.ceil(y1 * p)) + 1), np.arange(int(np.floor(x0 * p)) - 1, int(np.ceil(x1 * p)) + 1)
        if not len(i) or not len(j):
            return self
        X, Y = np.meshgrid((j + .5) / p, (i + .5) / p)
        k = np.clip(fn(X, Y) * p + .5, 0, 1)[..., None]
        I, J = np.meshgrid(i % self.H, j % self.W, indexing="ij")
        q = self.a[I, J]
        col = sc(c) * (1 if f is None else f(X, Y)[..., None])
        q[..., :3] = q[..., :3] * (1 - k) + col * k if q[..., 3].min() > .99 else np.where(q[..., 3:] > .01, q[..., :3] * (1 - k) + col * k, col)
        q[..., 3:] = np.maximum(q[..., 3:], k)
        self.a[I, J] = q
        return self

    def rect(self, x0, y0, x1, y1, c, f=None):
        return self.lay(x0, y0, x1, y1, lambda X, Y: np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y)), c, f)

    def poly(self, P, c, f=None):
        """convex outline"""
        P = np.asarray(P, float)
        a = P - P.mean(0)
        P = P[np.argsort(np.arctan2(a[:, 1], a[:, 0]))]
        E = np.roll(P, -1, 0) - P
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        return self.lay(*P.min(0), *P.max(0), lambda X, Y: np.min([(X - p[0]) * -e[1] + (Y - p[1]) * e[0] for p, e in zip(P, E)], 0), c, f)

    def line(self, P, w, c, closed=False, satin=0.0):
        """a drawn or embroidered line; satin: visible stitches across it"""
        P = np.asarray(P, float)
        n = len(P)
        run = 0.0
        for k in range(n if closed else n - 1):
            a, b = P[k], P[(k + 1) % n]
            l = max(np.linalg.norm(b - a), 1e-6)
            e = (b - a) / l

            def d(X, Y):
                t = np.clip((X - a[0]) * e[0] + (Y - a[1]) * e[1], 0, l)
                return w / 2 - np.hypot(X - a[0] - e[0] * t, Y - a[1] - e[1] * t)
            f = (lambda X, Y, r=run: 1 + satin * np.sin(((X - a[0]) * e[0] + (Y - a[1]) * e[1] + r + ((X - a[0]) * -e[1] + (Y - a[1]) * e[0]) * .5) * 6.28 / .28)) if satin else None
            lo, hi = np.minimum(a, b) - w / 2, np.maximum(a, b) + w / 2
            self.lay(*lo, *hi, d, c, f)
            run += l
        return self

    def dot(self, x, y, r, c, ry=None, turn=0.0):
        ry, s, k = ry or r, math.sin(math.radians(turn)), math.cos(math.radians(turn))
        m = max(r, ry)
        return self.lay(x - m, y - m, x + m, y + m, lambda X, Y: (1 - np.hypot(((X - x) * k + (Y - y) * s) / r, ((Y - y) * k - (X - x) * s) / ry)) * min(r, ry), c)

    def ring(self, x, y, r, w, c, satin=0.0):
        a = np.linspace(0, 2 * np.pi, max(12, int(r * 10)), endpoint=False)
        return self.line(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1), w, c, True, satin)

    def threads(self, amount=.10, seed=0):
        """uneven yarn along and across"""
        r = RNG(seed)
        a = 1 + amount * (r.normal(0, .5, (self.H, 1)) + r.normal(0, .5, (1, self.W)) + r.normal(0, .35, (self.H, self.W)))
        self.a[..., :3] *= a[..., None].clip(.5, 1.5)
        return self


def image(name, a):
    old = bpy.data.images.get(name)
    if old:
        return old
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=True)
    im.alpha_mode = "CHANNEL_PACKED"
    im.pixels.foreach_set(np.clip(a, 0, 1).astype(np.float32).ravel())
    im.pack()
    return im


# ================================================================ materials of this file
OWN, FAB = {}, {}


def kind(fabric):
    """decorator: m_<name>(blender name, c=colour, **options) becomes a material kind; fabric = the cloth it behaves like"""
    def put(fn):
        OWN[fn.__name__[2:]], FAB[fn.__name__[2:]] = fn, fabric
        return fn
    return put


def stuff(text):
    """makes a description with a kind of this file ("fugu blue dirt=.5") known to mat.py; other texts pass unchanged"""
    if not isinstance(text, str) or text in mat.DEFINED or text.split()[0] not in OWN:
        return text
    w = text.split()
    c, kw = {}, {}
    for x in w[1:]:
        if x[0] == "#":
            c = dict(c=x)
        elif "=" in x:
            k, v = x.split("=", 1)
            try:
                v = float(v)
            except ValueError:
                pass
            kw[k] = v
        else:
            kw["style"] = x
    def build(name):
        old = bpy.data.materials.get(text)                      # Part.mesh() leaves an empty material of this name behind, which mat.make() would return
        if old is not None:
            old.name = "old"
        m = OWN[w[0]](name, **c, **kw)
        if old is not None:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    return mat.define(text, build)


def fab(text, other="cotton"):
    w = text.split()[0]
    return FAB.get(w) or (w if w in FABRIC else other)


GRID = .15                                                      # mesh size of the simulated cloth in units (2 cm); .12 = finer and slower, half as many triangles again


def cloth_kw(mt, other="cotton"):
    return dict(mat=stuff(mt), fabric=fab(mt, other), h=GRID)


def mul(n, a, b):
    return n.math("MULTIPLY", a, b)


def times(n, col, f):
    return n.mix(1.0, col, (f, f, f) if np.isscalar(f) else f, "MULTIPLY")


def textile(n, col, pale=(.5, .46, .4), wear=.2, dirt=.25, seed=0, rough=.86, sheen=.12, weave=.3, dens=150, fuzz=.3, spec=.22, extra=None, crease=1.0, **kw):
    """finish of any figured cloth: col = colour socket; sun, dirt, rubbed edges, weave, small creases"""
    big, fine = n.noise(.55, 4, .6, seed=seed), n.noise(9, 4, .7, seed=seed + 1)
    col = times(n, col, n.ramp(big, .3, .7, .82, 1.1))
    col = n.mix(mul(n, n.ramp(fine, .35, .75), .22), col, times(n, col, .7))
    if wear:
        col = n.mix(mul(n, n.ramp(n.attr("edge", "Fac"), .02, .5), wear), col, n.mix(.45, times(n, col, 1.3), pale))
    col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .05, .6), .45), col, times(n, col, .5))
    col = mat.grime(n, col, dirt, seed)
    u = n.uv(1.0)
    h = n.math("ADD", mul(n, mul(n, n.wave(dens / 20, u, "X", .6), n.wave(dens / 20, u, "Y", .6)), .35 * weave), mul(n, n.noise(60, 3, .7, seed=seed), .5 * fuzz))
    nm = n.bump(h, .35, .012)
    if extra is not None:
        nm = n.bump(extra, .5, .03, nm)
    nm = n.bump(n.noise(2.2, 5, .55, dist=.6, seed=seed + 5), .25 * crease, .1, nm)
    ro = n.math("ADD", mul(n, n.math("SUBTRACT", fine, .5), .15), rough, clamp=True)
    return n.finish(col, ro, 0, nm, Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Specular_IOR_Level=spec, **kw)


def figured(name, ink, key, turn=0.0, scale=1.0, **kw):
    """cloth with a repeated picture; ink() -> Ink, drawn once"""
    n = mat.Net(name)
    im = bpy.data.images.get(key)
    if im is None:
        k = ink()
        im = image(key, k.a)
        im["w"], im["h"] = float(k.w), float(k.h)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image = im
    n.t.links.new(n.uv((13.46 / im["w"] / scale, 13.46 / im["h"] / scale), math.radians(turn)), t.inputs[0])
    return textile(n, t.outputs[0], **kw)


def bands(rng, W, total, colors, lo, hi):
    """stripes of random widths, mirrored in the middle -> [(x0, x1, colour)]"""
    out, x = [], 0.0
    while x < total / 2 - .01:
        w = min(rng.uniform(lo, hi), total / 2 - x)
        out.append((x, x + w, colors[rng.integers(len(colors))]))
        x += w
    return out + [(total - b, total - a, c) for a, b, c in out[::-1]]


FUGU = dict(blue=("#e3dccb", "#2b3f66", "#1c2743", "#e3dccb", "#5a7093"), dark=("#232a3e", "#161a28", "#dcd5c4", "#33466e"), white=("#e8e2d3", "#e8e2d3", "#ded6c2", "#9fb0c4", "#2c4168"), brown=("#cbb48a", "#7a4f2c", "#4b2e1a", "#e3d6b8"),
            red=("#e4dccb", "#8d2620", "#2a3c62", "#e4dccb"), green=("#e4dccb", "#2f5a3a", "#1f2c48", "#c8a040"), rust=("#8a5a33", "#6d4426", "#a87a4c", "#4a2f1c"))


@kind("canvas")
def m_fugu(name, c=None, style="blue", seed=0, turn=0.0, strip=10.0, dirt=.3, wear=.25, **kw):
    """handwoven strips (10 cm) with warp stripes, sewn side by side: northern smocks, country cloth. styles: FUGU"""
    cols = FUGU[style] if not c else (c, "#e4dccb", "#1f2a44", c)

    def ink():
        r = RNG(int(seed) + 11)
        k = Ink(strip * 4, 8, cols[0], 14)
        for q in range(4):
            s = RNG(int(seed) + 5 + q % 2)
            for a, b, col in bands(s, 0, strip, cols, .35, 1.5):
                k.rect(q * strip + a, -1, q * strip + b, 9, col)
        k.threads(.16, 3)
        for q in range(4):                                      # the seams
            k.a[:, int(q * strip * 14):int(q * strip * 14) + 2, :3] *= .55
        return k
    return figured(name, ink, "fugu %s %s %s %s" % (style, c, seed, strip), turn, dirt=dirt, wear=wear, weave=.8, dens=70, fuzz=.5, rough=.92, **kw)


KENTE = dict(gold=("#c9912a", "#1f5a35", "#9c241e", "#17130f", "#e0c25a"), blue=("#26396b", "#e6dfce", "#c69a35", "#182445", "#7f98b8"), royal=("#7a1a22", "#c9972f", "#1d2f5e", "#1e5535", "#e3dac4"), white=("#e6dfce", "#2a3d6c", "#e6dfce", "#1b2644", "#a9b6c6"),
             black=("#1b1715", "#c9912a", "#8f221d", "#275b38", "#e3dac4"), green=("#1f5a38", "#c9a02f", "#7c1c1c", "#15120f", "#e3dac4"))


@kind("cotton")
def m_kente(name, c=None, style="gold", seed=0, turn=0.0, dirt=.15, wear=.12, shine=.35, **kw):
    """Asante strip weave: warp stripes, and blocks of weft pattern in changing rows. styles: KENTE"""
    C = KENTE[style]

    def ink():
        r = RNG(int(seed) + 3)
        k = Ink(72, 54, C[0], 9)
        for q in range(6):
            y = q * 9.0
            for a, b, col in bands(RNG(int(seed) + q % 2), 0, 9.0, (C[0], C[0], C[1], C[2], C[3], C[4]), .3, 1.6):
                k.rect(-1, y + a, 73, y + b, col)
            x = (q % 2) * 9.0
            for b in range(4):
                x0, m = x + b * 18, r.integers(5)
                f, g = C[1 + (q + b) % 4], C[1 + (q + b + 2) % 4]
                k.rect(x0, y, x0 + 9, y + 9, f)
                if m == 0:                                      # bars
                    for i in range(6):
                        k.rect(x0 + i * 1.5 + .2, y, x0 + i * 1.5 + .8, y + 9, (g, C[0], C[3])[i % 3])
                elif m == 1:                                    # stepped hourglass
                    for i in range(6):
                        w = abs(i - 2.5) * 1.6 + .5
                        k.rect(x0 + i * 1.5, y + 4.5 - w, x0 + i * 1.5 + 1.5, y + 4.5 + w, g)
                        k.rect(x0 + i * 1.5, y + 4.5 - w * .45, x0 + i * 1.5 + 1.5, y + 4.5 + w * .45, C[0])
                elif m == 2:                                    # checks
                    for i in range(6):
                        for j in range(6):
                            if (i + j) % 2:
                                k.rect(x0 + i * 1.5, y + j * 1.5, x0 + i * 1.5 + 1.5, y + j * 1.5 + 1.5, g)
                elif m == 3:                                    # diamond in steps
                    for i in range(6):
                        w = 4.3 - abs(i - 2.5) * 1.6
                        k.rect(x0 + i * 1.5, y + 4.5 - w, x0 + i * 1.5 + 1.5, y + 4.5 + w, g)
                        k.rect(x0 + i * 1.5, y + 4.5 - w * .4, x0 + i * 1.5 + 1.5, y + 4.5 + w * .4, f)
                else:                                           # zigzag
                    for i in range(12):
                        z = abs(i % 6 - 3) * 1.1
                        for j in range(3):
                            k.rect(x0 + i * .75, y + z + j * 3 - .5, x0 + i * .75 + .75, y + z + j * 3 + .6, (g, C[0])[j % 2])
                for e in (x0, x0 + 8.55):
                    k.rect(e, y, e + .45, y + 9, C[3])
        k.threads(.12, 5)
        for q in range(6):
            k.a[int(q * 81):int(q * 81) + 1, :, :3] *= .5
        return k
    return figured(name, ink, "kente %s %s" % (style, seed), turn, dirt=dirt, wear=wear, weave=.6, dens=90, rough=.86 - shine * .4, spec=.22 + shine * .3, **kw)


def signs():
    """adinkra stamps as strokes in a square of +-1"""
    a = np.linspace(0, 2 * np.pi, 13)
    ci = lambda r, x=0, y=0, a0=0, a1=2 * np.pi, n=13: np.stack([x + r * np.cos(np.linspace(a0, a1, n)), y + r * np.sin(np.linspace(a0, a1, n))], 1)
    sp = lambda x, y, s, t=1: np.stack([x + s * np.linspace(.42, .04, 14) * np.cos(np.linspace(-1.57, 7.5, 14)), y + t * np.linspace(.42, .04, 14) * np.sin(np.linspace(-1.57, 7.5, 14))], 1)
    return [[ci(.9), ci(.55), ci(.2)],                                                                                                              # adinkrahene
            [sp(-.45, .4, 1), sp(.45, .4, -1), sp(-.45, -.4, 1, -1), sp(.45, -.4, -1, -1), [(-.45, 0), (.45, 0)]],                                       # ram's horns
            [[(-.9, -.6), (-.45, .6), (0, -.6), (.45, .6), (.9, -.6)], [(-.9, -.95), (.9, -.95)]],                                                      # nkyinkyim
            [[(0, .8), (.35, .95), (.8, .6), (.55, 0), (0, -.9), (-.55, 0), (-.8, .6), (-.35, .95), (0, .8)], [(0, .5), (0, -.5)]],                       # heart
            [[(0, .95), (0, -.95)]] + [[(0, y), (s * .7, y + .45)] for y in (-.7, -.3, .1, .4) for s in (1, -1)],                                         # fern
            [[(-.8, -.8), (-.8, .8), (.8, .8), (.8, -.8), (-.2, -.8)], [(-.35, -.35), (-.35, .35), (.35, .35), (.35, -.35)]],                             # fenced house
            [[(-.9, 0), (.9, 0)], [(0, -.9), (0, .9)], ci(.38), [(-.65, -.65), (-.3, -.3)], [(.65, .65), (.3, .3)], [(-.65, .65), (-.3, .3)], [(.65, -.65), (.3, -.3)]],  # star
            [ci(.4, 0, .5), [(0, .1), (0, -.95)], [(-.6, -.25), (.6, -.25)]]]


@kind("cotton")
def m_adinkra(name, c="#7a3420", ink="#17110d", seed=0, turn=0.0, dirt=.2, wear=.2, comb=1, **kw):
    """stamped mourning cloth: signs in squares between combed lines. russet, black (#231d1a) or white ground"""
    def draw():
        S = signs()
        k = Ink(80, 60, c, 10)
        for i in range(4):
            for j in range(3):
                g = S[(i * 3 + j * 5 + int(seed)) % len(S)]
                for a in range(4):
                    for b in range(4):
                        for P in g:
                            k.line(np.asarray(P, float) * 1.55 + (i * 20 + 3.4 + a * 4.4, j * 20 + 3.4 + b * 4.4), .5, ink)
        if comb:
            for i in range(4):
                for e in range(5):
                    k.rect(i * 20 + e * .32 - .7, 0, i * 20 + e * .32 - .56, 60, ink)
            for j in range(3):
                for e in range(5):
                    k.rect(0, j * 20 + e * .32 - .7, 80, j * 20 + e * .32 - .56, ink)
        return k.threads(.08, 2)
    return figured(name, draw, "adinkra %s %s %s" % (c, ink, seed), turn, dirt=dirt, wear=wear, **kw)


@kind("cotton")
def m_indigo(name, c="#1d2a4d", style="", seed=0, shine=.45, dirt=.1, wear=.45, ink="#aebfd0", turn=0.0, **kw):
    """Kano indigo, beaten until it shines like metal. style: "" plain, "tied" resist dots, "stripes" """
    def draw():
        k = Ink(40, 40, c, 10)
        r = RNG(int(seed))
        if style == "tied":
            for i in range(5):
                for j in range(5):
                    x, y = i * 8 + 4 * (j % 2), j * 8 + 2
                    for q in (1.0, 2.0, 2.9):
                        k.ring(x + r.normal(0, .15), y + r.normal(0, .15), q, .28, ink)
        elif style == "stripes":
            for i in range(20):
                k.rect(i * 2.0, 0, i * 2.0 + (.25 if i % 4 else .8), 40, ink)
        return k.threads(.16, 4)
    return figured(name, draw, "indigo %s %s %s %s" % (c, style, ink, seed), turn, dirt=dirt, wear=wear, rough=.82 - .5 * shine, spec=.3 + .4 * shine, sheen=.3, pale=(.10, .13, .26), **kw)


PRINTS = dict(check=2, stripe=1, dots=1, paisley=1, kanga=1, plaid=2, flowers=1, plain=0)


@kind("cotton")
def m_trade(name, c="#9a2a24", c2="#e6dcc6", c3="#23345a", style="check", size=1.0, seed=0, turn=0.0, dirt=.3, wear=.3, **kw):
    """European and Indian trade cloth. styles: check stripe dots paisley kanga plaid flowers plain; size = scale of the pattern"""
    def draw():
        k = Ink(24, 24, c, 14)
        r = RNG(int(seed) + 1)
        if style == "check":
            for i in range(6):
                k.a[int(i * 56):int(i * 56 + 28), :, :3] = k.a[int(i * 56):int(i * 56 + 28), :, :3] * .5 + sc(c2) * .5
            for i in range(6):
                k.a[:, int(i * 56):int(i * 56 + 28), :3] = k.a[:, int(i * 56):int(i * 56 + 28), :3] * .5 + sc(c2) * .5
        elif style == "plaid":
            for ax in (0, 1):
                for x, w, col in ((0, 3.2, c2), (5, .7, c3), (6.6, .7, c3), (10, 1.6, c2), (13.5, 4, c3), (20, .7, c2)):
                    s = [slice(None), slice(None)]
                    s[ax] = slice(int(x * 14), int((x + w) * 14))
                    k.a[tuple(s)][..., :3] = k.a[tuple(s)][..., :3] * .45 + sc(col) * .55
        elif style == "stripe":
            for x, w, col in ((0, 1.2, c2), (2.4, .4, c3), (4, 2.2, c3), (7, .5, c2), (8.5, .5, c2), (12, 1.2, c2), (14.4, .4, c3), (16, 2.2, c3), (19, .5, c2), (20.5, .5, c2)):
                k.rect(x, -1, x + w, 25, col)
        elif style == "dots":
            for i in range(6):
                for j in range(6):
                    k.dot(i * 4 + 2 * (j % 2) + 1, j * 4 + 1, .75, c2)
        elif style == "paisley" or style == "flowers":
            for i in range(4):
                for j in range(4):
                    x, y = i * 6 + 3 * (j % 2) + 2, j * 6 + 2
                    if style == "paisley":
                        a = np.linspace(0, 1, 16)
                        P = np.stack([x + 1.5 * np.cos(a * 6.28) * (.6 + .4 * a), y + 2.1 * np.sin(a * 6.28) + a * .7], 1)
                        k.line(P, .3, c2)
                        k.dot(x, y, .55, c3, .9, 30)
                    else:
                        for q in range(5):
                            k.dot(x + 1.1 * math.cos(q * 1.257), y + 1.1 * math.sin(q * 1.257), .62, c2)
                        k.dot(x, y, .5, c3)
        elif style == "kanga":
            for i in range(3):
                for j in range(3):
                    x, y = i * 8 + 4, j * 8 + 4
                    k.poly([(x - 3, y), (x, y + 3), (x + 3, y), (x, y - 3)], c2)
                    k.dot(x, y, 1.2, c3)
                    k.dot(x + 4, y + 4, .8, c3)
        return k.threads(.10, 2)
    return figured(name, draw, "trade %s %s %s %s %s" % (style, c, c2, c3, seed), turn, scale=size, dirt=dirt, wear=wear, **kw)


@kind("sack")
def m_raffia(name, c="#b8965a", style="plain", ink="#4a2e1c", seed=0, turn=0.0, dirt=.35, wear=.3, **kw):
    """palm-fibre cloth. styles: plain, kuba (cut pile in interlaced lozenges), stripes"""
    def draw():
        k = Ink(32, 32, c, 14)
        if style == "kuba":
            for i in range(4):
                for j in range(4):
                    x, y = i * 8 + 4, j * 8 + 4
                    for q, col in ((3.7, ink), (2.9, c), (2.1, ink), (1.3, c), (.6, ink)):
                        k.poly([(x - q, y), (x, y + q), (x + q, y), (x, y - q)], col)
                    k.line([(x - 4, y - 4), (x + 4, y + 4)], .5, ink)
                    k.line([(x - 4, y + 4), (x + 4, y - 4)], .5, c)
        elif style == "stripes":
            for i in range(4):
                k.rect(i * 8, -1, i * 8 + 2, 33, ink)
                k.rect(i * 8 + 3, -1, i * 8 + 3.5, 33, ink)
        return k.threads(.30, 6)
    return figured(name, draw, "raffia %s %s %s %s" % (style, c, ink, seed), turn, dirt=dirt, wear=wear, weave=1.6, dens=46, fuzz=.6, rough=.9, sheen=.05, pale=(.6, .5, .32), **kw)


FAB["raffia"] = "canvas"


# ---------------------------------------------------------------- skins
def hairy(n, col, c, dirt=.15, seed=0, rough=.62, lie=1.0, wear=.15, long=1.0):
    """finish of a skin with the hair on: short strokes along the hang of the skin"""
    v = n.uv((11 / long, 1.7 / long))
    s = n.noise(2.0, 4, .7, vec=v, dist=.6)
    col = times(n, col, n.ramp(s, .28, .72, .55, 1.22))
    col = times(n, col, n.ramp(n.noise(.8, 4, .6, seed=seed), .3, .7, .8, 1.1))
    col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, times(n, col, .45))
    col = n.mix(mul(n, n.ramp(n.attr("edge", "Fac"), .05, .5), wear), col, times(n, col, 1.5))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(s, .55, .05)
    nm = n.bump(n.noise(1.2, 4, .6, seed=seed + 2), .3, .12, nm)
    return n.finish(col, rough, 0, nm, Sheen_Weight=.22, Sheen_Roughness=.35, Specular_IOR_Level=.4)


def pelt_image(key, w, h, draw, px=12):
    im = bpy.data.images.get(key)
    if im is None:
        k = draw()
        im = image(key, k.a)
        im["w"], im["h"] = float(w), float(h)
    return im


def pelt(name, key, draw, w, h, scale=1.0, turn=0.0, **kw):
    n = mat.Net(name)
    im = pelt_image(key, w, h, draw)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image = im
    q = n.uv((13.46 / w / scale, 13.46 / h / scale), math.radians(turn))
    d = n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, 0, i0=n.put("ShaderNodeVectorMath", {"operation": "SUBTRACT"}, 0, i0=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(1), Scale=6.0, Detail=3.0), i1=(.5, .5, .5)), Scale=.03)
    n.t.links.new(n.put("ShaderNodeVectorMath", {"operation": "ADD"}, 0, i0=q, i1=d), t.inputs[0])
    return hairy(n, t.outputs[0], None, **kw)


def scatter_tile(r, w, h, gap, tries=4000):
    """random places in a tile, at least gap apart also across the borders"""
    P = np.zeros((0, 2))
    for q in r.random((tries, 2)) * (w, h):
        d = np.abs(P - q)
        d = np.minimum(d, np.array([w, h]) - d)
        if not len(P) or np.hypot(*d.T).min() > gap:
            P = np.concatenate([P, q[None]])
    return P


@kind("hide")
def m_leopard(name, c="#c08a45", ink="#1a110b", seed=0, **kw):
    """leopard skin: rosettes of 3-5 blots round a darker middle"""
    def draw():
        r = RNG(int(seed) + 2)
        k = Ink(46, 46, c, 12)
        dark = "#%02x%02x%02x" % tuple(int(x * 255 * .74) for x in sc(c))
        for x, y in scatter_tile(r, 46, 46, 4.3):
            q, a0 = r.uniform(1.35, 1.95), r.uniform(0, 6.28)
            k.dot(x, y, q * .95, dark, q * .8, r.uniform(0, 180))
            m = r.integers(3, 6)
            for i in range(m):
                a = a0 + i * 6.283 / m + r.normal(0, .12)
                w = 6.283 / m * r.uniform(.58, .86) / 2
                b = np.linspace(a - w, a + w, 5)
                k.line(np.stack([x + q * np.cos(b), y + q * np.sin(b)], 1), r.uniform(.62, 1.0), ink)
        for x, y in scatter_tile(r, 46, 46, 3.4, 260):
            if k.a[int(y * 12) % 552, int(x * 12) % 552, 0] > .6:
                k.dot(x, y, r.uniform(.3, .5), ink, r.uniform(.35, .7), r.uniform(0, 180))
        return k
    return pelt(name, "leopard %s %s" % (c, seed), draw, 46, 46, seed=int(seed), **kw)


@kind("hide")
def m_genet(name, c="#b7a585", ink="#241a14", seed=0, **kw):
    """genet or civet: rows of dark spots along the back on greyish buff"""
    def draw():
        r = RNG(int(seed) + 7)
        k = Ink(20, 24, c, 14)
        for i in range(8):
            for j in range(8):
                k.dot(i * 2.5 + r.normal(0, .15) + 1, j * 3 + (i % 2) * 1.5 + r.normal(0, .2), r.uniform(.5, .75), ink, r.uniform(.9, 1.35), r.normal(0, 14))
        return k
    return pelt(name, "genet %s %s" % (c, seed), draw, 20, 24, seed=int(seed), **kw)


@kind("hide")
def m_cow(name, c="#241812", patch="", cover=.38, size=1.0, fleck=0.0, seed=0, dirt=.15, **kw):
    """cattle hide with the hair on; patch = colour of the blotches, cover their share, fleck 0..1 = small speckles as on Nguni cattle"""
    n = mat.Net(name)
    col = n.mix(n.ramp(n.noise(1.1, 4, .6, seed=int(seed)), .3, .7), shade(rgb(c), .75), shade(rgb(c), 1.25))
    if patch:
        p = rgb(patch)
        a = n.noise(.62 / size, 3, .5, vec=n.uv(1.0), dist=.7, seed=0) if not seed else n.noise(.62 / size, 3, .5, vec=n.put("ShaderNodeVectorMath", {"operation": "ADD"}, 0, i0=n.uv(1.0), i1=(seed * 3.7, seed * 2.3, 0)), dist=.7)
        a = n.math("ADD", a, mul(n, n.math("SUBTRACT", n.noise(14, 2, .6), .5), .035))
        lim = .5 + (.5 - cover) * .52
        f = n.ramp(a, lim - .008, lim + .008)
        if fleck:
            v = n.voronoi(3.2, vec=n.uv(1.0))
            f = n.math("MAXIMUM", f, mul(n, n.ramp(v, .22, .16), n.ramp(a, lim - .20 * fleck, lim - .05, 0, 1)))
        col = n.mix(f, col, p)
    return hairy(n, col, None, dirt=dirt, seed=int(seed), **kw)


@kind("hide")
def m_beast(name, c="#9a6a3c", under="", band="", seed=0, dirt=.2, long=1.0, **kw):
    """any plain-haired skin: antelope, lion, goat, monkey; under = lighter belly side, band = dark stripe down the back"""
    n = mat.Net(name)
    col = n.mix(n.ramp(n.noise(1.3, 4, .6, seed=int(seed)), .3, .7), shade(rgb(c), .7), shade(rgb(c), 1.25))
    if under or band:
        u = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1.0))
        if band:
            col = n.mix(n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.math("ABSOLUTE", u), 3.14 * 1.3)), .35, .15), col, rgb(band))
        if under:
            col = n.mix(n.ramp(n.noise(.5, 3, .5, seed=int(seed) + 4), .48, .62), col, rgb(under))
    return hairy(n, col, None, dirt=dirt, seed=int(seed), long=long, **kw)


@kind("wool")
def m_strand(name, c="#4a3424", rough=.55, sheen=.35, vary=.18, tip=None, **kw):
    """single hairs, raffia, threads (see strands()): uv v runs from root 0 to tip 1"""
    n = mat.Net(name)
    c = rgb(c)
    col = n.mix(n.ramp(n.noise(1.6, 4, .6), .3, .7), shade(c, 1 - vary), shade(c, 1 + vary))
    if tip:
        col = n.mix(n.ramp(n.put("ShaderNodeSeparateXYZ", None, 1, Vector=n.uv(1.0)), .4, .95), col, rgb(tip))
    return n.finish(col, rough, 0, None, Sheen_Weight=sheen * .5, Sheen_Roughness=.4, Specular_IOR_Level=.38)


@kind("cotton")
def m_stitch(name, c="#e8dfc4", art="riga", rough=.55, seed=0, **kw):
    """embroidery: a drawn picture (ART) on a panel with uv 0-1; between the threads one sees the cloth"""
    key = "stitch %s %s" % (art, c)
    im = bpy.data.images.get(key)
    if im is None:
        im = image(key, ART[art](c).a)
    n = mat.Net(name)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = im, "CLIP"
    n.t.links.new(n.uv(1.0), t.inputs[0])
    col = mat.grime(n, times(n, t.outputs[0], n.ramp(n.noise(2, 4, .6), .3, .7, .8, 1.1)), .2)
    lum = n.put("ShaderNodeRGBToBW", None, 0, Color=t.outputs[0])
    return n.finish(col, rough, 0, n.bump(n.math("ADD", lum, t.outputs[1]), .5, .02), Alpha=n.ramp(t.outputs[1], .35, .65), Sheen_Weight=.2, Specular_IOR_Level=.4)


# ================================================================ needlework pictures (seen from the front, y up, in cm)
def dagi(k, x, y, s, c, w=.45):
    """the northern knot: two interlaced loops in a square"""
    a = np.linspace(0, 2 * np.pi, 49)
    k.line(np.stack([x + s * np.sin(2 * a) * (1 + .12 * np.cos(4 * a)), y + s * np.sin(3 * a + .5) * .95], 1), w, c, True, .15)
    k.line([(x - s, y - s), (x + s, y - s), (x + s, y + s), (x - s, y + s)], w, c, True, .15)


def zigzag(k, a, b, amp, step_, w, c):
    a, b = np.asarray(a, float), np.asarray(b, float)
    l = np.linalg.norm(b - a)
    n = max(2, int(l / step_))
    e = (b - a) / l
    t = np.linspace(0, l, n + 1)
    k.line(a + e * t[:, None] + np.array([-e[1], e[0]]) * (amp * (np.arange(n + 1) % 2 * 2 - 1))[:, None], w, c, False, .1)


def art_riga(c):
    """the 'knives' on the breast of a babban riga: neck band, pocket on the wearer's left, long points, and the drum on his right"""
    k = Ink(56, 60, None, 13)
    k.a[..., :3] = sc(c)
    for d in (0, .9, 1.8, 4.2, 5.0):                            # neck: a slanting slit
        k.line([(28 - 9.5 - d, 60), (28 - 7 - d * .9, 53), (28 - d * .15, 42.5 - d), (28 + 7 + d * .9, 53), (28 + 9.5 + d, 60)], .42, c, False, .15)
    for s in (1, -1):
        zigzag(k, (28 + s * 12.3, 60), (28 + s * 9.6, 52.6), .9, 1.0, .32, c)
        zigzag(k, (28 + s * 9.6, 52.6), (28 + s * .6, 40.2), .9, 1.0, .32, c)
    x0, x1, y0, y1 = 31, 53, 12, 34                              # pocket
    for d in (0, .8, 3.4, 4.1):
        k.line([(x0 + d, y0 + d), (x1 - d, y0 + d), (x1 - d, y1 - d), (x0 + d, y1 - d)], .42, c, True, .15)
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        a, b, m = np.array(a, float), np.array(b, float), np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        zigzag(k, a + (m - a) * .19, b + (m - b) * .19, .8, .95, .3, c)
    for i in range(3):
        for j in range(3):
            dagi(k, 37 + i * 5, 18 + j * 5, 1.75, c, .36)
    for x, h, lean in ((34.5, 20, -1.2), (40, 23, .4), (45.5, 21, 1.6), (50.5, 17, 2.8)):   # knives up
        for q in (0, .75):
            k.line([(x - 2.2 + q, y1 + .2), (x + lean, y1 + h - q * 6), (x + 2.2 - q, y1 + .2)], .4, c, False, .15)
        for t in np.linspace(.08, .75, 9):
            w = (2.2 - .9) * (1 - t)
            k.line([(x + lean * t - w, y1 + h * t), (x + lean * t + w, y1 + h * t + .5)], .3, c)
    for x, h, lean in ((22.5, 33, -.6), (17.0, 27, -2.2)):         # knives down
        for q in (0, .75):
            k.line([(x - 2.2 + q, 45), (x + lean, 45 - h + q * 6), (x + 2.2 - q, 45)], .4, c, False, .15)
        for t in np.linspace(.06, .78, 12):
            w = 1.3 * (1 - t)
            k.line([(x + lean * t - w, 45 - h * t), (x + lean * t + w, 45 - h * t - .5)], .3, c)
    for r in (6.6, 5.9, 4.3, 3.6, 1.2):                          # the drum
        k.ring(9, 32, r, .42, c, .15)
    for a in np.arange(0, 6.28, 6.283 / 24):
        k.line([(9 + 4.4 * math.cos(a), 32 + 4.4 * math.sin(a)), (9 + 5.8 * math.cos(a + .13), 32 + 5.8 * math.sin(a + .13))], .34, c)
    dagi(k, 9, 32, 2.1, c, .36)
    return k


def art_drum(c):
    """circle for the back of a robe"""
    k = Ink(30, 30, None, 13)
    k.a[..., :3] = sc(c)
    for r in (13.4, 12.6, 9.8, 9.0, 5.4, 4.7):
        k.ring(15, 15, r, .45, c, .15)
    for a in np.arange(0, 6.28, 6.283 / 36):
        k.line([(15 + 9.9 * math.cos(a), 15 + 9.9 * math.sin(a)), (15 + 12.5 * math.cos(a + .09), 15 + 12.5 * math.sin(a + .09))], .36, c)
    for a in np.arange(0, 6.28, 6.283 / 8):
        dagi(k, 15 + 7.2 * math.cos(a), 15 + 7.2 * math.sin(a), 1.15, c, .3)
    dagi(k, 15, 15, 3.0, c, .5)
    return k


def art_neck(c):
    """collar work of kaftans, smocks and shirts: V band with rows of points and a tongue down the breast"""
    k = Ink(36, 44, None, 14)
    k.a[..., :3] = sc(c)
    for d in (0, .8, 3.0, 3.8):
        k.line([(18 - 8.6 - d, 44), (18 - 7.5 - d, 39), (18 - 1.4 - d * .8, 27), (18 - 1.4 - d * .8, 10 - d), (18 + 1.4 + d * .8, 10 - d), (18 + 1.4 + d * .8, 27), (18 + 7.5 + d, 39), (18 + 8.6 + d, 44)], .4, c, False, .15)
    for s in (1, -1):
        zigzag(k, (18 + s * 9.4, 39), (18 + s * 2.9, 26.6), .65, .85, .28, c)
        zigzag(k, (18 + s * 2.9, 26.6), (18 + s * 2.9, 9), .65, .85, .28, c)
        for t in np.linspace(0, 1, 9):
            x, y = 18 + s * (12.0 - 7.4 * t), 40 - 13.5 * t
            k.poly([(x - .75, y - .2), (x + .75, y - .2), (x + s * .9, y - 2.4)], c)
    dagi(k, 18, 3.6, 2.1, c, .4)
    return k


def art_lembd(c):
    """silver and gold applique of an Ethiopian war cape: rows of rosettes, scrolls and points"""
    k = Ink(40, 40, None, 12)
    k.a[..., :3] = sc(c)
    for i in range(4):
        for j in range(4):
            x, y = i * 10 + 5 * (j % 2), j * 10 + 3
            for a in np.arange(0, 6.28, 6.283 / 8):
                k.dot(x + 1.7 * math.cos(a), y + 1.7 * math.sin(a), .62, c, .34, math.degrees(a))
            k.dot(x, y, .6, c)
            for s in (1, -1):
                a = np.linspace(0, 4.6, 12)
                k.line(np.stack([x + s * (3.0 + (1.9 - .33 * a) * np.sin(a)), y + 3.4 + (1.9 - .33 * a) * np.cos(a)], 1), .34, c)
            k.line([(x, y + 2.3), (x, y + 7.2)], .3, c)
    for q in range(2):
        k.rect(0, q * 20 - .25, 40, q * 20 + .15, c)
    return k


ART = dict(riga=art_riga, drum=art_drum, neck=art_neck, lembd=art_lembd)


@kind("cotton")
def m_needle(name, c="#e6dfcf", ink="#2c4a78", ink2="", seed=0, dirt=.2, wear=.2, turn=0.0, **kw):
    """cloth closely embroidered in rows: trouser legs, hems, saddle cloths"""
    def draw():
        k = Ink(12, 24, c, 14)
        b = ink2 or ink
        for y in (0, 12):
            for e in (.4, 1.1, 5.0, 5.7, 11.2):
                k.rect(-1, y + e, 13, y + e + .3, ink)
            for i in range(8):
                k.line([(i * 1.5, y + 1.8), (i * 1.5 + .75, y + 4.4), (i * 1.5 + 1.5, y + 1.8)], .32, ink)
            for i in range(3):
                dagi(k, i * 4 + 2, y + 8.4, 1.45, b, .32)
                k.dot(i * 4, y + 8.4, .4, ink)
        return k
    return figured(name, draw, "needle %s %s %s" % (c, ink, ink2), turn, dirt=dirt, wear=wear, **kw)


@kind("velvet")
def m_lembd(name, c="#4a1420", ink="#d8d2c2", seed=0, metal=1.0, dirt=.12, **kw):
    """velvet with applied silver (ink #d8d2c2) or gold (#d9aa4a) work"""
    key = "lembdwork %s" % ink
    im = pelt_image(key, 40, 40, lambda: art_lembd(ink))
    n = mat.Net(name)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image = im
    n.t.links.new(n.uv(13.46 / 40), t.inputs[0])
    v = shade(rgb(c), .9)
    f = n.ramp(t.outputs[1], .35, .65)
    col = n.mix(f, n.mix(n.ramp(n.noise(1.3, 4, .6), .3, .7), shade(v, .7), shade(v, 1.2)), times(n, t.outputs[0], n.ramp(n.noise(6, 4, .7), .3, .7, .6, 1.05)))
    col = mat.grime(n, col, dirt, 0)
    nm = n.bump(t.outputs[1], .6, .035)
    nm = n.bump(n.noise(2.2, 5, .55, dist=.6), .22, .1, nm)
    return n.finish(col, n.ramp(f, 0, 1, .85, .34), mul(n, f, metal), nm, Sheen_Weight=n.ramp(f, 0, 1, .6, 0), Sheen_Roughness=.35)


# ================================================================ strands: fur, tails, raffia, fringes
def fall_lines(P, D, L, seg=5, fall=.75, shape=None, gap=.3, down=DOWN):
    """centre lines (n, seg + 1, 3) of things that start at P in direction D and hang down, L cm long, gap cm outside of shape"""
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    D, G = unit(np.broadcast_to(np.asarray(D, float), (n, 3))), unit(np.broadcast_to(np.asarray(down, float), (n, 3)))
    l = (np.broadcast_to(np.asarray(L, float), (n,)) * CM / seg)[:, None]
    Q = np.zeros((n, seg + 1, 3))
    Q[:, 0] = P
    for k in range(1, seg + 1):
        f = 1 - (1 - min(fall, .99)) ** (k / seg * 3)
        q = Q[:, k - 1] + unit(D * (1 - f) + G * f) * l
        if shape is not None:
            q = shape.out(q, gap * CM)
            q = Q[:, k - 1] + unit(q - Q[:, k - 1]) * l
            q = shape.out(q, gap * CM * .7)
        Q[:, k] = q
    return Q


def strands(P, D, L, N=None, w=.22, seg=5, fall=.75, shape=None, gap=.25, wave=.04, freq=1.0, lock=0, clump=.7, seed=0, taper=.12, tint=.18, root=.55, tip=1.1, mt="strand #c9b78f", W=None, down=DOWN, turn=.6, Q=None):
    """many single hairs or fibres as thin tapering ribbons -> Part. P roots, D directions, L lengths (cm), N side that faces out, w width (cm); fall 0..1 how soon they hang; shape: kept outside of it;
    wave: bends (share of the length), lock: every so many neighbours draw together to a point (clump 0..1); tint: difference between strands, root/tip: brightness at the ends; W {bone: weights of the roots, or (n, seg + 1)}"""
    r = RNG(seed)
    Q = fall_lines(P, D, L, seg, fall, shape, gap, down) if Q is None else np.asarray(Q, float)
    n, m = len(Q), Q.shape[1]
    s = np.linspace(0, 1, m)
    l = np.linalg.norm(np.diff(Q, axis=1), axis=2).sum(1)
    T = unit(np.gradient(Q, axis=1))
    N = unit(np.cross(T[:, 0], (.3, 1, .2)) + 1e-6) if N is None else unit(np.broadcast_to(np.asarray(N, float), (n, 3)))
    if wave:
        a = unit(np.cross(T, N[:, None]) + 1e-7)
        b = np.cross(a, T)
        ph, fr = r.uniform(0, 6.28, (n, 2)), freq * r.uniform(.5, 1.5, (n, 2))
        u, v = (np.sin(ph[:, i:i + 1] + 6.28 * fr[:, i:i + 1] * s) - np.sin(ph[:, i:i + 1]) for i in (0, 1))
        Q = Q + (wave * l)[:, None, None] * s[None, :, None] ** .7 * (a * u[..., None] + b * (v * .6)[..., None])
    if lock > 1:
        g = np.arange(n) // lock
        k = np.bincount(g)[:, None, None]
        c = np.zeros((g.max() + 1, m, 3))
        np.add.at(c, g, Q)
        c = (c / k)[g]
        Q = c + (Q - c) * (1 - clump * s[None, :, None] ** 1.3)
    if shape is not None and (wave or lock):
        Q = np.concatenate([Q[:, :1], shape.out(Q[:, 1:].reshape(-1, 3), gap * CM * .6).reshape(n, m - 1, 3)], 1)
    T = unit(np.gradient(Q, axis=1))
    M = unit(N + r.normal(0, turn, (n, 3)))
    S = unit(np.cross(T, M[:, None]) + 1e-7)
    h = np.broadcast_to(np.asarray(w, float), (n,))[:, None] * CM / 2 * np.interp(s, (0, .15, .6, 1), (.7, 1, .85, taper))[None]
    V = np.stack([Q - S * h[..., None], Q + S * h[..., None]], 2).reshape(-1, 3)
    i0 = (np.arange(n)[:, None] * m + np.arange(m - 1)[None]) * 2
    F = np.stack([i0, i0 + 1, i0 + 3, i0 + 2], -1).reshape(-1, 4)
    k = np.arange(m - 1)
    uv = np.stack([np.tile([0, .02, .02, 0], (m - 1, 1)), np.stack([s[k], s[k], s[k + 1], s[k + 1]], 1)], -1)
    p = Part(V, F, uv=np.broadcast_to(uv, (n, m - 1, 4, 2)).reshape(-1, 2), mat=stuff(mt))
    b = r.normal(1, tint, (n, 1)).clip(1 - 2 * tint, 1 + 2 * tint) * (root + (tip - root) * s[None] ** .7)
    p.at["tint"] = np.repeat(np.repeat(b.reshape(-1), 2)[:, None], 3, 1) - 1
    if W is not None:
        p.w = {b_: np.repeat(np.broadcast_to(np.asarray(x, float).reshape(n, -1), (n, m)).reshape(-1), 2) for b_, x in W.items()}
    return p


def weights_at(o, P, trunk=False, follow=1.0):
    """{bone: (n,)} of what is worn nearest to the points. trunk: the arms do not move it; follow < 1: the hips hold a share"""
    P = np.asarray(P, float).reshape(-1, 3)
    w = o.weights(Part(P, lv=[], fs=[0]), smooth=0).w
    z = np.zeros(len(P))
    if trunk:
        for b in [b for b in w if b[1:] in ("Arm", "Forearm", "Hand", "Shoulder") or "Twist" in b or "Finger" in b]:
            w["Ribcage"] = w.get("Ribcage", z) + w.pop(b)
    if follow < 1:
        for b in [b for b in w if b[1:] in ("Leg", "Shin", "Foot", "Toe1")]:
            x = w[b] * (1 - follow)
            w[b], w["Pelvis"] = w[b] - x, w.get("Pelvis", z) + x
    return w


def pick(W, i):
    return {b: x[i] for b, x in W.items()}


def scatter_on(p, n, r, where=None):
    """n random places on a Part, evenly by area -> points, normals, weights, base places; where(base): density 0..1"""
    t, _ = p.tris()
    q = p.lv[t]
    A, B, C = (p.v[q[:, k]] for k in range(3))
    a = np.linalg.norm(np.cross(B - A, C - A), axis=1)
    base = p.at.get("base", p.v)
    if where is not None:
        a = a * np.clip(where(base[q].mean(1)), 0, 1)
    s = np.cumsum(a)
    i = np.searchsorted(s, r.random(n) * s[-1]).clip(0, len(q) - 1)
    u, v = r.random((2, n))
    f = u + v > 1
    u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
    w = np.stack([1 - u - v, u, v], 1)
    mix = lambda X: sum(X[q[i, k]] * (w[:, k:k + 1] if X.ndim > 1 else w[:, k]) for k in range(3))
    return mix(p.v), unit(mix(p.normals())), {b: mix(x) for b, x in p.w.items()}, mix(base)


def fur(o, c, length=3.0, n=5000, mt="strand #7a5230", tip=None, lift=.45, flow=DOWN, w=.28, seg=3, vary=.35, where=None, lock=7, clump=.55, seed=0, label="fur", fall=.35, whirl=.3, gap=.1, **kw):
    """hair on a garment c (Cloth) or weighted Part. length cm, number or fn(base places); flow = the way it lies; where(base) 0..1 density; lift 0 flat .. 1 on end"""
    p, t = (c.part, c.thick) if isinstance(c, Cloth) else (c, 0)
    r = RNG(seed + 3)
    k = max(1, lock)
    P, N, W, B = scatter_on(p, max(1, n // k), r, where)
    i = np.repeat(np.arange(len(P)), k)
    F = np.asarray(flow(B) if callable(flow) else np.broadcast_to(flow, P.shape), float)
    F = unit(F - N * (F * N).sum(1, keepdims=True) + 1e-6)
    a = whirl * (wob(B[:, 1] * 1.7 + B[:, 2] * .9, seed) + wob(B[:, 2] * 2.3 - B[:, 0], seed + 1))
    F = F * np.cos(a)[:, None] + np.cross(N, F) * np.sin(a)[:, None]
    L = (length(B) if callable(length) else np.full(len(P), float(length)))[i] * r.uniform(1 - vary, 1 + vary, len(i))
    S = np.cross(N, F)
    R = P[i] + N[i] * t * .8 + (S[i] * r.normal(0, .5, (len(i), 1)) + F[i] * r.normal(0, .5, (len(i), 1))) * CM * min(1.2, .25 * np.mean(L) ** .5)
    D = unit(F[i] * (1 - lift) + N[i] * lift + r.normal(0, .13, (len(i), 3)))
    q = strands(R, D, L, N[i], w=w, seg=seg, fall=fall, lock=k, clump=clump, W=pick(W, i), mt=mt + (" tip=" + tip if tip else ""), seed=seed, gap=gap, **{**dict(wave=.05, root=.5, tip=1.12), **kw})
    o.layer(q, label, None, False, grow=False)
    return q


def edge_fur(o, c, edge, length=2.0, mt="strand #7a5230", gap=.16, w=.2, seg=2, seed=0, side=None, label="fur", lock=5, out=.7, **kw):
    """hairs sticking out along a cut edge of a skin"""
    r = RNG(seed)
    out_ = []
    for P, N, closed in c.edges(edge, side, n=gap * CM):
        T = np.gradient(P, axis=0)
        I = unit(np.cross(T, N))
        n = len(P)
        D = unit(I * out + N * .25 + r.normal(0, .2, (n, 3)))
        out_.append(strands(P - I * .3 * CM + N * c.thick * r.uniform(.1, 1, (n, 1)), D, length * r.uniform(.6, 1.2, n), N, w=w, seg=seg, fall=.3, lock=lock, clump=.5, W=o._from(c, P), mt=mt, seed=seed, wave=.04, **kw))
    q = join(out_)
    if len(q.v):
        o.layer(q, label, None, False, grow=False)
    return q


def tuft_ring(o, P, N, D, length=22, n=30, spread_=.45, mt="strand #ddd2ba", w=.24, seg=6, fall=.72, seed=0, W=None, down=DOWN, shape=None, r=.8, lock=6, clump=.75, label="tails", vary=.3, gap=.3, **kw):
    """bunches of long hair (cow tails) at points P: n hairs each, starting in direction D"""
    q = RNG(seed)
    k = len(P)
    i = np.repeat(np.arange(k), n)
    m = len(i)
    L = (np.broadcast_to(np.asarray(length, float), (k,)) * q.uniform(.8, 1.15, k))[i] * q.uniform(1 - vary, 1.05, m)
    j = np.repeat(q.normal(0, 1, (m // lock + 1, 3)), lock, 0)[:m] * .75 + q.normal(0, .45, (m, 3))
    d = unit(np.broadcast_to(D, (k, 3))[i] + j * spread_)
    W = W or weights_at(o, P)
    p = strands(P[i] + q.normal(0, r * .4 * CM, (m, 3)), d, L, N[i], w=w * q.uniform(.7, 1.3, m), seg=seg, fall=fall, shape=shape, gap=gap, W=pick(W, i), down=np.broadcast_to(down, (k, 3))[i], mt=mt, seed=seed, lock=lock, clump=clump, **{**dict(wave=.05, tint=.15), **kw})
    o.layer(p, label, None, False, grow=False)
    return p


# ================================================================ lines round the body
def neck_line(o, drop=6.0, wide=1.0, back=0.0, n=60):
    """closed line round the neck that hangs drop cm below the pit of the neck in front, back cm below the nape behind; wide 1 = close to the neck"""
    z = 10.45 - drop * CM
    zb = 10.75 - back * CM
    s = min(1.0, .62 + drop / 40) * wide
    P = [(1.4, 0, z), (1.35, .55 * s, z + (10.4 - z) * .28), (.95, .95 * s, z + (10.55 - z) * .72), (.1, 1.0 * wide, 10.72), (-.55, .75 * wide, 10.7 * .6 + zb * .4), (-.9, 0, zb)]
    P = P + [(a, -b, c) for a, b, c in P[-2:0:-1]]
    Q, _, _, _ = o.lineup(P, .25, True, tight=14, shape=o.core)
    return Q


def over_shoulder(o, side=1, low=-80, z="navel", over=.95):
    """closed line over one shoulder (1 = left) and down to the other hip"""
    return o.sling(side, low, Z(z), 1.0, over=over, wear=False)[1]


def string_of(o, P, r=.22, mt="leather #2a1a12", closed=True, twist=True, lift=.1, label="cords"):
    """a cord along P -> points and outward normals, for hang_on()"""
    o.cord(P, r, mt, twist, closed, lift, label, tight=4, shape=o.core)
    Q, N, _, _ = o.lineup(P, lift + r * 2, closed, 4, .08, o.core)
    return Q, N


def hang_on(o, items, P, N, at=None, spread_=None, label="charms", lean=.15, seed=0, trunk=True):
    """small things (cm, back on x = 0, looking to +X, hung up at the origin, hanging to -Z) along a line. at = shares of the line; or spread_ = (from, to) evenly"""
    P, N = np.asarray(P, float), np.asarray(N, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    at = np.linspace(*(spread_ or (0, 1)), len(items)) if at is None else np.asarray(at, float)
    r = RNG(seed)
    i = np.array([min(np.searchsorted(d, (a % 1.0) * d[-1]), len(P) - 1) for a in at])
    W = weights_at(o, P[i], trunk)
    q = []
    for j, (p, k) in enumerate(zip(items, i)):
        x = unit(N[k] * (1, 1, .25))
        y = unit(np.cross((0, 0, 1), x))
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([x, y, np.cross(x, y)], 1) @ rot("x", r.normal(0, lean * 60)), P[k]
        q.append(p.copy().scale(CM).xf(m).skin({b: float(v[j]) for b, v in W.items() if v[j] > .02}))
    q = join(q)
    o.layer(q, label, None, False, grow=False)
    return q


def rings(o, limb="LArm", t=(.88, .97), n=4, r=.28, mt="brass", spiral=False, flat=1.0, lift=0.0, tilt=.01, seg=28, sides=8, mats=None, label="rings", seed=0):
    """wire rings, bracelets, anklets, arm rings on LArm RArm LLeg RLeg between two shares of the limb. spiral: one long wire; flat < 1: bands"""
    side = 1 if limb[0] == "L" else -1
    ax = o.arm_axis() if "Arm" in limb else o.leg_axis()
    q = RNG(seed)
    a = np.linspace(-180, 180, seg, endpoint=False)
    s = np.linspace(t[0], t[1], n + 1 if spiral else n)
    P, D = o.ring_out(ax, s, a, side)
    P = P + D * (lift + r) * CM
    down = unit(ax[2] - ax[1] if t[0] > .5 else ax[1] - ax[0]) * (1, side, 1)
    out = []
    o_ = ring(sides, 1.0)
    if spiral:
        k = (np.arange(seg) / seg)[None, :, None]
        L = (P[:-1] * (1 - k) + P[1:] * k).reshape(-1, 3)
        out.append(tube(L, r * CM, sides, mt))
    else:
        for i in range(n):
            L = P[i] + down * (np.cos(np.radians(a - q.uniform(0, 360))) * tilt * q.uniform(.3, 1.5) * 4)[:, None]
            m = (mats or [mt])[i % len(mats or [mt])]
            if flat == 1:
                out.append(tube(L, r * CM * (q.uniform(.9, 1.1)), sides, m, closed=True))
            else:                                               # a band: wide along the limb
                T = unit(np.roll(L, -1, 0) - np.roll(L, 1, 0))
                E = unit(np.cross(D[i], T))
                V = L[:, None] + E[:, None] * (o_[None, :, :1] * r * CM / flat) + D[i][:, None] * (o_[None, :, 1:] * r * CM)
                g = grid(V, wrap=True, mat=m, wrap_rows=True)
                out.append(g if (g.normals() * (g.v - np.repeat(L, sides, 0))).sum() > 0 else g.flip())
    p = join(out)
    p = o.weights(p, smooth=0)
    o.layer(p, label, None, False, grow=False)
    return p


# ================================================================ small things in cm: back on x = 0, looking to +X, hung up at the origin, hanging down
def packet(w=4.5, h=5.0, t=1.3, mt="leather #5a2f1c wear=.6", loop=.5, boss=None):
    """flat sewn case with something hard in it: leather charm, silver Koran case"""
    u, f = np.array([-1, -.86, -.72, 0, .72, .86, 1]), np.array([0, .06, .8, 1, .8, .06, 0])
    Y, Q = np.meshgrid(u * w / 2, u * h / 2)
    X = .2 + (t - .2) * f[:, None] * f[None]
    g = grid(np.stack([X, Y, Q], -1), mat=mt)
    b = np.concatenate([np.arange(6), np.arange(6, 48, 7), np.arange(48, 42, -1), np.arange(42, 0, -7)])
    e = g.v[b]
    s = grid(np.stack([e * (0, 1, 1), e]), wrap=True, mat=mt)
    p = join([g if g.normals()[24, 0] > 0 else g.flip(), s if (s.normals() * (s.v * (0, 1, 1))).sum() > 0 else s.flip()])
    if boss:
        p = p + join([ball(.55, boss, 8, (.7, 1, 1)).move(t * .96, 0, 0)] + [ball(.26, boss, 6).move(t * .78, y * w * .27, z * h * .27) for y in (1, -1) for z in (1, -1)])
    p = p.move(0, 0, -h / 2 - loop)
    return p + tube([(.35, -w * .22, -loop - .1), (.45, 0, .12), (.35, w * .22, -loop - .1)], .16, 5, mt) if loop else p


def roll_case(L=6.5, r=.85, mt="leather #6b2a1c wear=.6", rim=None, loop=.6):
    """a tube lying crosswise (written charm, silver talisman tube)"""
    q = [(0, 0), (r * .8, 0), (r * 1.12, .25), (r * 1.12, .6), (r, .75), (r, L - .75), (r * 1.12, L - .6), (r * 1.12, L - .25), (r * .8, L), (0, L)]
    p = lathe(q, 10, mt, "y").move(r, -L / 2, -loop - r)
    for y in (-1, 1):
        p = p + tube([(r * .4, y * L * .3, -loop - r * .4), (r, y * L * .3, .15), (r * 1.7, y * L * .3, -loop - r * .5)], .15, 5, rim or mt)
    return p


def horn(L=10, r=1.15, mt="horn #2c2018", wrap="leather #7a2a1c wear=.5", bend=.25, side=1):
    """medicine horn: tip down, the mouth bound with leather or red cloth"""
    t = np.linspace(0, 1, 9)
    P = np.stack([r * 1.1 + .4 * np.sin(t * 2), side * bend * L * t ** 2, -.7 - t * L * .95], 1)
    p = tube(P, r * (1 - t) ** .8 + .06, 8, mt)
    k = t[:4]
    p = p + tube(P[:4], (r * (1 - k) ** .8 + .06) * 1.14, 8, wrap) + tube(P[2:4] * 1.0, (r * (1 - t[2:4]) ** .8) * 1.3, 8, wrap)
    return p + tube([(r * .6, -r * .5, -.8), (r * .8, 0, .15), (r * .6, r * .5, -.8)], .15, 5, wrap)


def cowrie(s=1.0):
    a = ball(1.0, "shell #e8e0cc", 8, (.55 * s, .72 * s, 1.0 * s)).move(.35 * s, 0, -s)
    return a + ball(1.0, "horn #3a2a1c", 6, (.16 * s, .10 * s, .72 * s)).move(.86 * s, 0, -s)


def bell(s=1.0, mt="brass"):
    return lathe([(0, -.1), (.35, 0), (.62, -.5), (.75, -1.3), (1.0, -1.9), (.92, -1.95), (.6, -1.2)][::-1], 10, mt).scale(s).move(.8 * s, 0, 0)


def claw(L=4.5, r=.5, mt="bone #d9ccaa", side=1):
    t = np.linspace(0, 1, 6)
    return tube(np.stack([r + t * .3, side * L * .28 * t ** 2, -t * L], 1), r * (1 - t ** 1.6) + .05, 6, mt)


def disc(r=4.0, mt="gold", rays=16, dome=.9, hang=True):
    """breast plate of gold (akrafokonmu), silver or brass: ridges and rays"""
    q = np.array([(0, dome), (.14, dome * 1.05), (.2, dome * .7), (.42, dome * .62), (.46, dome * .85), (.52, dome * .85), (.56, dome * .5), (.86, dome * .3), (.9, dome * .5), (.97, dome * .42), (1, .12), (1, 0)])
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    k = 1 + .30 * np.cos(a * rays)[None] * ((q[:, 0] > .55) & (q[:, 0] < .88) | (q[:, 0] > .2) & (q[:, 0] < .44))[:, None]
    V = np.stack([q[:, 1:] * k, q[:, :1] * np.cos(a) * r, q[:, :1] * np.sin(a) * r], -1)
    g = grid(V, wrap=True, mat=mt)
    g = g if g.normals()[60, 0] > 0 else g.flip()
    return g.move(0, 0, -r - .4) if hang else g


def tassel(L=12, r=1.1, mt="strand #8d231d", head="wool #c8962e", n=36, seed=0):
    a = RNG(seed).uniform(0, 6.28, n)
    d = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    p = strands(np.array([r * 1.1, 0, -1.6]) * CM + d * r * .5 * CM, d * .5 + DOWN, L * RNG(seed + 1).uniform(.85, 1.05, n), d, w=.22, seg=3, fall=.9, mt=mt, seed=seed, wave=.03, taper=.7)
    p = p.scale(1 / CM)
    p.at = {k: v for k, v in p.at.items() if k == "tint"}
    return p + lathe([(0, .1), (.5 * r, 0), (.95 * r, -.6), (1.0 * r, -1.3), (.72 * r, -1.75), (.78 * r, -2.1), (.6 * r, -2.4), (0, -2.4)][::-1], 10, head).move(r * 1.1, 0, 0)


def gourd(h=12, mt="lacquer #8a5a2c rough=.4 coat=.3", neck=.32, stopper="wood #4a3020"):
    """calabash bottle"""
    q = [(0, -1), (.30, -.985), (.47, -.86), (.5, -.70), (.42, -.52), (.2, -.38), (neck * .5, -.26), (neck * .42, -.08), (neck * .5, 0)]
    p = lathe([(x * h * .72, z * h) for x, z in q], 18, mt)
    return (p + lathe([(0, -.03 * h), (neck * .3 * h, -.02 * h), (neck * .34 * h, .05 * h), (0, .07 * h)], 10, stopper)).move(h * .36, 0, -.05 * h)


def bag(w=16, h=17, t=5, mt="leather #6b4526 wear=.5", flap=.55, fringe_=0, strap=None):
    """hide or leather shoulder bag with a flap"""
    u, f = np.linspace(-1, 1, 11), None
    f = np.clip(1 - np.abs(u) ** 3.2, 0, 1) ** .55
    Y, Q = np.meshgrid(u * w / 2, (u * h / 2)[::1])
    X = .3 + (t - .3) * f[:, None] * f[None] * (1 - .25 * (u[:, None] + 1) / 2)
    g = grid(np.stack([X, Y * (1 - .06 * u[:, None]), Q], -1), mat=mt)
    g = g if g.normals()[60, 0] > 0 else g.flip()
    m = max(4, int(11 * flap))
    X2 = X[-m:] + .35
    k = np.linspace(1, 0, m)[:, None]
    F = np.stack([X2, Y[-m:] * 1.03, Q[-m:] + .15 - 1.6 * (1 - np.abs(u) ** 2)[None] * k], -1)
    fl = grid(F, mat=mt)
    fl = (fl if fl.normals()[m * 5, 0] > 0 else fl.flip()).solid(.25)
    p = join([g, fl, lathe([(.75, 0), (.7, .35), (0, .5)], 10, "horn #3a2a1c", "x").move(t * .95, 0, h / 2 - h * flap * .82)]).move(0, 0, -h / 2)
    if fringe_:
        y = np.linspace(-w * .46, w * .46, int(w * 1.6))
        s = strands(np.stack([0 * y + t * .3, y, 0 * y - h + .4], 1) * CM, (0, 0, -1), fringe_, (1, 0, 0), w=.3, seg=3, mt="strand #6b4526", taper=.8, seed=3).scale(1 / CM)
        p = p + s
    return p


def charm(kind_="", r=None, mats=("leather #5a2f1c wear=.6", "leather #33201a wear=.5", "leather #7a2c1c wear=.6"), silver=.12, scale=1.0, metal="silver"):
    """one charm of the kind packet tube horn cowrie bell claw disc, with chance in its size and colour (r = a random generator)"""
    r = r or RNG(0)
    kind_ = kind_ or r.choice(["packet"] * 6 + ["tube"] * 2 + ["horn"])
    m = metal if r.random() < silver else mats[r.integers(len(mats))]
    s = scale * r.uniform(.8, 1.25)
    if kind_ == "packet":
        w = r.uniform(3.2, 5.2) * s
        return packet(w, w * r.uniform(.9, 1.3), r.uniform(1.0, 1.7), m, boss=m if m == metal else None)
    if kind_ == "tube":
        return roll_case(r.uniform(5, 8) * s, r.uniform(.7, 1.0) * s, m)
    if kind_ == "horn":
        return horn(r.uniform(7, 12) * s, r.uniform(.9, 1.3) * s, wrap=mats[r.integers(len(mats))], side=r.choice([-1, 1]))
    return dict(cowrie=lambda: cowrie(s), bell=lambda: bell(s), claw=lambda: claw(4.5 * s, side=r.choice([-1, 1])), disc=lambda: disc(2.0 * s, metal, 10))[kind_]()


def places(c, gap=5.5, seed=0, where=None, tries=3000):
    """places on the shell of c about gap cm apart; where(base) > 0"""
    r = RNG(seed)
    P, N, W, B = scatter_on(c.part, tries, r)
    if where is not None:
        B = B[where(B) > 0]
    out, g, cell = [], {}, gap * CM
    for b in B:
        k = tuple((b // cell).astype(int))
        if all(np.linalg.norm(b - q) > cell for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1) for q in g.get((k[0] + i, k[1] + j, k[2] + l), ())):
            g.setdefault(k, []).append(b)
            out.append(b)
    return np.array(out).reshape(-1, 3)


def sew(o, c, items, B, turn=8, lift=.0, center=True, label="charms", seed=0):
    """things (cm) sewn on the garment c at places B of its shell; center: their middle lies on the place"""
    P, N = c.at(B, c.thick + lift * CM)
    W, r, q = o._from(c, P), RNG(seed), []
    for j, (p, x) in enumerate(zip(P, N)):
        k = items[j % len(items)]
        y = unit(np.cross((0, 0, 1), x) + 1e-6)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([x, y, np.cross(x, y)], 1) @ rot("x", r.normal(0, turn)), p
        z = (k.v[:, 2].min() + k.v[:, 2].max()) / 2 if center else 0
        q.append(k.copy().move(0, 0, -z).scale(CM).xf(m).skin({b: float(v[j]) for b, v in W.items() if v[j] > .02}))
    q = join(q)
    o.layer(q, label, None, False, grow=False)
    return q


def amulets(o, c, gap=6.0, where=None, mix=dict(packet=7, tube=2, horn=1.2, cowrie=.8), mats=("leather #5a2f1c wear=.6", "leather #33201a wear=.5", "leather #7a2c1c wear=.6"), silver=.15, metal="silver", scale=1.0, sleeves=True, seed=0, kinds=16, label="amulets"):
    """charms sewn all over a garment. gap: distance in cm; where(base places) > 0 limits them; mix: how many of each kind; silver: share of metal cases"""
    r = RNG(seed)
    B = places(c, gap, seed, lambda P: np.minimum(np.where(o.is_arm(P) & (not sleeves), -1, 1), 1 if where is None else where(P)))
    n = list(mix)
    pr = np.array([mix[k] for k in n], float)
    it = [charm(n[r.choice(len(n), p=pr / pr.sum())], r, mats, silver, scale, metal) for _ in range(kinds)]
    return sew(o, c, it, B, seed=seed, label=label)


def cartridge(L=7.0, r=.62, case="brass", ball_="copper"):
    """rifle round, bullet down"""
    q = [(0, 0), (r * 1.08, 0), (r * 1.08, -.12), (r * .92, -.2), (r, -.3), (r * .95, -L * .52), (r * .62, -L * .62), (r * .6, -L * .72)]
    return lathe(q[::-1], 8, case).move(r, 0, L * .4) + lathe([(r * .56, -L * .7), (r * .5, -L * .85), (r * .25, -L * .97), (0, -L)][::-1], 8, ball_).move(r, 0, L * .4)


# ================================================================ skins, aprons, tails
def flaps(o, items, waist=7.35, ease=.4, flare=3, full=(1.0, 1.06), fabric="suede", belt="hide #7a5232", belt_w=2.2, fur_=1.4, label="skins", seed=0, thick=None, **kw):
    """skins or cloths hanging from a belt, all in one simulation. items = dicts: at (angle), width, hem (height), mat, corner (cm, rounded), rag (cm, uneven edge), paws (cm the legs of the skin hang lower), tail (cm), taper (narrower below, share)"""
    items = [{**dict(at=180, width=44, hem="knee", mat="cow", corner=6, rag=1.0, paws=0, tail=0, taper=0.0), **i} for i in items]
    zw = Z(waist)
    low = min(Z(i["hem"]) - max(i["paws"], i["tail"]) * CM for i in items)
    R = 1.32

    def edge(i, k):
        zh, half = Z(i["hem"]), i["width"] * CM / 2

        def fn(P):
            y = np.radians((o.angle(P) - i["at"] + 180) % 360 - 180) * R
            z = P[:, 2]
            u = np.clip((zw - z) / (zw - zh), 0, 1.2)
            h = half * (1 - i["taper"] * u) + i["rag"] * CM * wob(z * 3.1 + np.sign(y) * 2, seed + k) * np.clip(u * 3, 0, 1)
            c = i["corner"] * CM
            over = np.clip((zh + c - z) / max(c, .01), 0, 1)
            h = h - c * (1 - np.sqrt(np.clip(1 - over ** 2, 0, 1)))
            f = np.maximum(np.abs(y) - h, zh + i["rag"] * CM * wob(y * 4.3, seed + k + 9) - z)
            for d, at, w in ((i["paws"], .74, 2.4), (i["tail"], 0, 1.6)):
                if d:
                    s = np.abs(np.abs(y) - at * half) if at else np.abs(y)
                    f = np.minimum(f, np.maximum(s - w * CM * np.clip(1.25 - (zh - z) / (d * CM) * .55, .3, 1.3), zh - d * CM - z))
            return f
        return fn
    F = [edge(i, k) for k, i in enumerate(items)]
    cut = dict(skin=lambda P: np.min([f(P) for f in F], 0))
    c = o.skirt(label, stuff(items[0]["mat"]), h=GRID, fabric=fabric, waist=waist, hem=low, ease=ease, flare=flare, full=full, cuts=cut, areas=[(f, stuff(i["mat"])) for f, i in list(zip(F, items))[1:] if i["mat"] != items[0]["mat"]], thick=thick, **kw)
    if any(fab(i["mat"]) == "hide" for i in items):
        lined(o, c)
    if fur_:
        for i, f in zip(items, F):
            if fab(i["mat"]) == "hide":
                edge_fur(o, c, "skin", fur_, "strand " + hair_of(i["mat"]), seed=seed)
                break
    if belt:
        o.belt(zw, belt_w, stuff(belt), label="belt", thick=.45, crown=.25)
    return c


def lined(o, c, mt="suede #a98a62"):
    """another material on the inner side of a garment: bare leather inside skins, a coloured lining in capes"""
    for l in o.layers[::-1]:
        if l.get("cloth") is c:
            p = l["part"]
            l["part"] = p.mat(stuff(mt), np.arange(len(p.fs) - 1) >= len(c.part.fs) - 1)
            break
    return c


def waist_line(o, z=7.35, n=72):
    """points and outward normals round the waist as it is now: take them before the skins are hung on, and lay the cord there afterwards"""
    P, N = o.spot(np.linspace(-180, 180, n, endpoint=False), Z(z))
    for _ in range(4):
        P = P * .5 + (np.roll(P, 1, 0) + np.roll(P, -1, 0)) * .25
    N = N * (1, 1, 0)
    return P, unit(N)


def waist_cord(o, line, r=.55, mt="hide #6b4a30", up=0.0, out=.45, strands_=3, turns=20, label="belt", flat=1.0):
    """twisted cord on a waist_line(), up: cm higher"""
    P, N = line
    s = np.linspace(0, 1, 170, endpoint=False)
    k = np.arange(len(P) + 1) / len(P)
    C, M = (np.stack([np.interp(s, k, np.append(q[:, j], q[0, j])) for j in range(3)], 1) for q in (P, N))
    C = C + M * (out + r * .6) * CM + (0, 0, up * CM)
    p = []
    for j in range(strands_):
        a = 2 * np.pi * (s * turns + j / strands_)
        p.append(tube(C + (M * np.cos(a)[:, None] * flat + np.array([0, 0, 1.0]) * np.sin(a)[:, None]) * r * .52 * CM, r * .56 * CM, 5, stuff(mt), closed=True))
    g = o.weights(join(p), smooth=2)
    o.layer(g, label, None, False, grow=False)
    return g


def hair_of(text):
    """colour of single hairs for a skin material"""
    w = [x for x in text.split() if x[0] == "#"]
    return w[0] if w else dict(leopard="#b98a4c", genet="#a89878", cow="#241812", beast="#9a6a3c").get(text.split()[0], "#8a6a48")


def tails(o, angles, z=7.3, length=28, r=1.2, mt="strand #8f8064", band=None, n=46, hair=3.4, seed=0, follow=.92, jitter=3, out=.4, every=2.6, label="tails", vary=.12, core=None):
    """animal tails or twisted strips of fur hanging from the belt at these angles. band: second colour in rings (genet); mt, band may be lists, taken in turn"""
    q = RNG(seed)
    a = np.asarray(angles, float)
    k = len(a)
    P, N = o.spot(a + q.normal(0, jitter, k) * .5, Z(z) + q.normal(0, .5, k) * CM)
    L = length * q.uniform(1 - vary, 1 + vary, k)
    sg = 9
    Q = fall_lines(P + N * r * .5 * CM, N * out + DOWN, L, sg, .92, o.core, r * .85)
    W = {b: x.reshape(k, sg + 1) for b, x in weights_at(o, Q.reshape(-1, 3), follow=follow).items()}
    t = np.linspace(0, 1, sg + 1)
    pro = np.interp(t, (0, .1, .7, 1), (.55, .8, .7, .15)) * r * .62 * CM
    parts = []
    ms, bs = ([x] if isinstance(x, (str, type(None))) else list(x) for x in (mt, band))
    for i in range(k):
        m, b = stuff(ms[i % len(ms)]), bs[i % len(bs)]
        g = tube(Q[i], pro, 6, m, caps=False)
        g.at["tint"] = np.full((len(g.v), 3), -.5)
        g.w = {x: np.repeat(v[i], 6) for x, v in W.items()}
        s = np.sort(q.random(n)) ** .9 * .97
        f = s * sg
        j = np.minimum(f.astype(int), sg - 1)
        fr = (f - j)[:, None]
        X = Q[i][j] * (1 - fr) + Q[i][j + 1] * fr
        T = unit(Q[i][j + 1] - Q[i][j])
        A = unit(np.cross(T, q.normal(0, 1, (n, 3))))
        ringed = (np.floor(s * L[i] / every) % 2).astype(int) if b else np.zeros(n, int)
        parts.append(g)
        for col in ((0, 1) if b else (0,)):
            e = ringed == col
            if e.any():
                parts.append(strands(X[e] + A[e] * np.interp(s[e], t, pro)[:, None], T[e] + A[e] * .42, hair * q.uniform(.75, 1.15, e.sum()), A[e], w=.30, seg=2, fall=.4, mt=stuff(b) if col else m, seed=seed + i, root=.6, wave=.03, W={x: v[i][j][e] for x, v in W.items()}, down=T[e]))
    p = join(parts)
    o.layer(p, label, None, False, grow=False)
    return p


GENET, MONKEY, CIVET, LEOPARDTAIL = ("strand #a59576", "strand #2a1f18"), ("strand #56524c", "strand #2b2826"), ("strand #6f6554", "strand #1f1814"), ("strand #b98c50", "strand #1d130c")


def cow_tails(o, where="arms knees", length=(17, 25), mt="strand #ded4bd", tufts=11, n=34, band="hide #6b4a30", arm=.36, knee=.56, spread_=.42, seed=0, vary=.3):
    """amashoba: bunches of long cow-tail hair tied above the elbows and below the knees, hanging over forearms and shins. where: arms, knees, or single limbs LArm RArm LLeg RLeg; length (arms, legs) cm"""
    out = []
    L = [("LArm", "RArm") if w == "arms" else ("LLeg", "RLeg") if w in ("knees", "legs") else (w,) for w in where.split()]
    for i, limb in enumerate(x for l in L for x in l):
        side, ar = 1 if limb[0] == "L" else -1, "Arm" in limb
        ax = o.arm_axis() if ar else o.leg_axis()
        t = arm if ar else knee
        a = np.linspace(-180, 180, tufts, endpoint=False)
        d = unit(ax[1] - ax[0] if t < .45 else ax[2] - ax[1]) * (1, side, 1)
        for k, (dt, f) in enumerate(((0, 1.0), (.022, .85))):
            P, D = o.ring_out(ax, [t - dt], a + k * 180 / tufts, side)
            P, D = P[0], D[0]
            W = weights_at(o, P)
            key = max(W, key=lambda b: W[b].sum())
            tuft_ring(o, P + D * .5 * CM, D, D * .55 + d, (length[0] if ar else length[1]) * f, n, spread_, mt, seed=seed + i * 7 + k, W={key: np.ones(len(P))}, down=d * .75 + DOWN * .25 if ar else DOWN, shape=o.env, gap=.4, vary=vary)
        if band:
            out.append(rings(o, limb, (t - .035, t + .004), 3, .42, stuff(band), label="bands", seed=seed + i, sides=6))
    return out


def tail_collar(o, length=24, mt="strand #ded4bd", tufts=30, n=26, drop=1.0, wide=1.12, back=1.0, cord_="hide #6b4a30", seed=0, spread_=.3, rows=2, sides=1.0):
    """umgexo: cow tails tied to a cord round the neck, falling over breast, shoulders and back; length cm, or (front, side, back)"""
    P = neck_line(o, drop, wide, back)
    Q, N, T, S = o.lineup(P, .5, True, 6, shape=o.core)
    L = np.broadcast_to(np.asarray(length, float), (3,)) if np.ndim(length) else np.array([length, length * .8, length * 1.1])
    for k in range(rows):
        i = (np.linspace(0, len(Q), tufts, endpoint=False) + k * len(Q) / tufts / 2).astype(int) % len(Q)
        p, m = Q[i], N[i]
        ang = np.abs(np.degrees(np.arctan2(p[:, 1], p[:, 0] - .1)))
        l = np.interp(ang, (0, 90, 180), L) * (1 - .18 * k)
        d = unit(m * (.5, .9, .2) + DOWN * .8 + np.stack([0 * ang, np.sign(p[:, 1]) * .25 * np.sin(np.radians(ang)), 0 * ang], 1))
        q = tuft_ring(o, p + m * (.2 + .5 * k) * CM, m, d, l, n, spread_, mt, seed=seed + k, seg=7, fall=.8, W=weights_at(o, p, True), shape=o.env, gap=.5)
        W = weights_at(o, q.v, True)                               # each hair lies on what is below it
        nb = 14
        q.w = {b: np.repeat(np.repeat(x[::2].reshape(-1, 8).mean(1), 8), 2) if len(x) % 16 == 0 else x for b, x in W.items()}
    if cord_:
        o.cord(P, .7, stuff(cord_), True, True, .3, "cords", shape=o.core)
    return Q, N


def raffia_skirt(o, z=7.5, length=42, n=900, mt="strand #c0a062 rough=.6", layers=3, w=.34, ease=.5, band="raffia", seed=0, label="skirt", flare=.22, ends=None, vary=.12, tuck=None, tip=None):
    """a skirt of single raffia fibres on a cord. ends = {angle: share of the length} for skirts longer behind; tuck (angle from, to): open there"""
    q = RNG(seed)
    m = n // layers
    for k in range(layers):
        a = np.sort(q.uniform(-180, 180, m))
        if tuck:
            a = a[(a < tuck[0]) | (a > tuck[1])]
        P, N = o.spot(a, Z(z) - k * .35 * CM + q.normal(0, .2, len(a)) * CM)
        L = length * q.uniform(1 - vary, 1.03, len(a)) * (1 if not ends else np.interp(a, *zip(*sorted(ends.items())))) * (1 - .05 * k)
        d = DOWN + N * (flare + .06 * k) + q.normal(0, .05, (len(a), 3))
        Q = fall_lines(P + N * (ease + .35 * k) * CM, d, L, 8, .8, o.core, .5 + .3 * k)
        W = {b: x.reshape(len(a), 9) for b, x in weights_at(o, Q.reshape(-1, 3), follow=.85).items()}
        p = strands(None, None, None, N, w=w, seg=8, Q=Q, mt=mt + (" tip=" + tip if tip else ""), lock=4, clump=.55, seed=seed + k, taper=.5, W=W, wave=.025, shape=o.core, gap=.5, root=.62, tint=.14)
        o.layer(p, label, None, False, grow=k == layers - 1 and False)
    if band:
        o.belt(z, 2.6, stuff(band), label="belt", thick=.5, crown=.3, lift=(ease + .5))
    return p


# ================================================================ large helpers for cloth
def rags(o, hem=None, amount=5.0, holes=4, seed=0, sleeve=None, size=3.0):
    """cuts={...} for top, legs, skirt, mantle ...: torn hem (amount cm), holes, and torn sleeves (sleeve = share where they end)"""
    r = RNG(seed)
    C = np.stack([r.uniform(-1.4, 1.4, holes), r.uniform(-1.6, 1.6, holes), r.uniform((Z(hem) if hem is not None else 5) + .4, 9.6, holes)], 1) if holes else np.zeros((0, 3))
    out = {}
    if hem is not None:
        zh = Z(hem)

        def torn(P):
            a = np.arctan2(P[:, 1], P[:, 0] + .1) * 1.4
            t = np.abs(wob(a * 5, seed, 7, 1, 6)) * .7 + np.clip(wob(a * 2.1, seed + 1) - .35, 0, 1) * 1.6
            return np.where(o.is_arm(P), -1, zh + amount * CM * t - P[:, 2])
        out["torn"] = torn
    if sleeve:
        L = 4.5

        def frayed(P):
            t, a, _ = o.limb_place(P, "arm")
            return np.where(o.is_arm(P), (t - sleeve + amount * CM / L * np.abs(wob(np.radians(a) * 2.2 + np.sign(P[:, 1]) * 2, seed + 4, 6, 1, 5)) * .8) * L, -1)
        out["frayed"] = frayed
    if holes:
        def hole(P):
            f = np.full(len(P), -1.0)
            for i, c in enumerate(C):
                q = P - c * np.array([1, 1, 1])
                d = np.hypot(q[:, 1], q[:, 2] * .7) if abs(c[0]) > .5 else np.hypot(q[:, 0], q[:, 2] * .7)
                same = P[:, 0] * c[0] > 0 if abs(c[0]) > .5 else P[:, 1] * c[1] > 0
                w = size * CM * r_[i] * (1 + .25 * np.sin(5 * np.arctan2(q[:, 2], q[:, 1] + q[:, 0]) + i))
                f = np.maximum(f, np.where(same, w - d, -1))
            return f
        r_ = r.uniform(.35, 1, holes)
        out["hole"] = hole
    return out


def patches(o, c, n=5, mats=("cotton #a98f62", "cotton #6f6a58", "cotton #8a4a32"), size=9, seed=0, where=None):
    """mending patches sewn on with coarse stitches"""
    r = RNG(seed)
    B = places(c, size * 1.8, seed, where)
    B = B[r.permutation(len(B))[:n]]
    for i, b in enumerate(B):
        w, h, t = size * r.uniform(.6, 1.1) * CM / 2, size * r.uniform(.6, 1.1) * CM / 2, r.normal(0, .2)
        N = o._shell_normals(c, b[None])[0]
        y = unit(np.cross((0, 0, 1), N) + 1e-6)
        z = np.cross(N, y)
        u = np.linspace(-1, 1, 6)
        U, V = np.meshgrid(u, u)
        X = b + (y * math.cos(t) + z * math.sin(t)) * (U * w)[..., None] + (z * math.cos(t) - y * math.sin(t)) * (V * h)[..., None]
        o.panel(c, X, stuff(mats[i % len(mats)]), lift=.05, thick=.12, label="patches")
        e = np.concatenate([X[0], X[1:, -1], X[-1, ::-1][1:], X[::-1][1:, 0]])
        e = b + (e - b) * .9
        P, M = c.at(path(e, 18, True), c.thick + .30 * CM)
        D = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
        S = np.cross(M, D)
        q = join([tube([p - s * .5 * CM, p + s * .5 * CM], .10 * CM, 4, "linen #d8ccb0") for p, s in zip(P, S)])
        q.w = o._from(c, q.v)
        o.layer(q, "patches", None, False, grow=False)


def folds(o, P, width=11, n=6, depth=1.0, mt="cotton #e6dfcf", lift=.25, label="wrap", seed=0, ends=(1, 1), closed=False, border=None, trunk=True, tight=14, shape=None, wild=1.0, slant=.5):
    """a long cloth laid in folds along the points P over everything worn: ends of a shamma over the shoulder, rolled sleeves, scarves, slings. width cm (or list along the line), n folds, border = (material, share of the width) coloured edge"""
    Q, N, T, S = o.lineup(P, lift, closed, tight, shape=shape)
    r, k = RNG(seed), len(Q)
    s = np.arange(k) * .11
    w = np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(np.atleast_1d(width))), np.atleast_1d(width)) * (1 + .08 * wob(s * 1.3, seed))
    u = np.linspace(-.5, .5, n * 7 + 1)
    X = Q[:, None] + S[:, None] * (u[None, :, None] * w[:, None, None] * CM)
    sh = shape or o.env
    C, M, d = sh.near(X.reshape(-1, 3))
    d = d.reshape(k, -1)
    M = M.reshape(k, -1, 3)
    M = unit(M * .5 + N[:, None] * .7)
    X = X + M * np.clip(lift * CM - d, -.10, .6)[..., None]
    for _ in range(3):                                          # taut along, soft across
        X[1:-1] = X[1:-1] * .5 + (X[:-2] + X[2:]) * .25
        X[:, 1:-1] = X[:, 1:-1] * .6 + (X[:, :-2] + X[:, 2:]) * .2
    e = np.sort(np.concatenate([[-.02, 1.02], np.linspace(0, 1, n + 1)[1:-1] + r.uniform(-.3, .3, n - 1) / n]))
    v = u[None] + .5 + slant * .2 * wob(s, seed + 1)[:, None] + .05 * wild * wob(s[:, None] * 2.3 + u[None] * 7, seed + 2)
    i = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
    x = np.clip((v - e[i]) / (e[i + 1] - e[i]), 0, 1)
    f = r.uniform(.45, 1, len(e))[i] * np.sin(np.pi * x ** .72) ** .75
    rim = np.clip((.5 - np.abs(u)) * n * 1.8, 0, 1) ** .6
    en = np.ones(k) if closed else np.interp(np.linspace(0, 1, k), (0, .06, .94, 1), (ends[0], 1, 1, ends[1]))
    V = X + M * ((-.15 + depth * (.25 + .8 * f + .12 * wob(s[:, None] * 5 + u[None] * 11, seed + 4)) * rim[None] * en[:, None]) * CM)[..., None]
    mt = stuff(mt)
    g = grid(V, mat=mt, wrap_rows=closed)
    g = g if (g.normals() * np.repeat(N, len(u), 0)).sum() > 0 else g.flip()
    if border:
        uu = np.repeat(((u[1:] + u[:-1]) / 2 + .5)[None], len(g.fs) // (len(u) - 1), 0).reshape(-1)
        g.mats.append(stuff(border[0]))
        g.mi = (uu < border[1]).astype(int) if len(uu) == len(g.mi) else g.mi
    g = o.weights(g, smooth=4)
    if trunk:
        z = np.zeros(len(g.v))
        for b in [b for b in g.w if b[1:] in ("Forearm", "Hand") or "Twist" in b or "Finger" in b]:
            g.w["Ribcage"] = g.w.get("Ribcage", z) + g.w.pop(b)
    o.layer(g, label, None, False, grow=True)
    return g


def stitch(o, c, art, y0, y1, z0, z1, color="#e8dfc4", back=False, rows=30, cols=26, lift=.05, label="embroidery"):
    """embroidered picture (ART) lying on the garment c between y0..y1 (cm, + = wearer's left) and heights z0..z1"""
    Y, H = np.meshgrid(np.linspace(y0, y1, cols) * CM, np.linspace(Z(z0), Z(z1), rows))
    P, N = c.at(o.front(c, Y, H, back).reshape(-1, 3), c.thick + lift * CM)
    U, V = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    if back:
        U = 1 - U
    g = grid(P.reshape(rows, cols, 3), mat=stuff("stitch %s art=%s" % (color, art)), uv=np.stack([U, V], -1))
    g = g if (g.normals() * N).sum() > 0 else g.flip()
    g.w = o._from(c, P)
    o.layer(g, label, None, False, grow=False)
    return g


def split(hem, z="crotch", gap=6):
    """vents= for riders: the skirts part in front and behind and fall on both sides of the horse"""
    return [(0, z, gap), (180, z, gap)]


# ================================================================ garments used everywhere
class behaves:
    """with behaves(o, "cotton"): cape() and poncho() take their weight from the material name only; this gives it for the kinds of this file"""

    def __init__(self, o, fabric):
        self.o, self.f = o.__dict__.get("o", o), fabric          # a Soldier keeps its Outfit in .o

    def __enter__(self):
        self.o._fabric = lambda m, other: self.f

    def __exit__(self, *a):
        del self.o._fabric


def shirt(o, mt="cotton #d8cfba", hem="seat", sleeve=.95, ease=(3, 3.5, 3), arm=(4, 4, 1.8), neck=(7.8, 9), collar=0.0, cuff=0.0, open_=None, full=(1.14, 1.22, 1.14), ragged=0, seed=0, label="shirt", vents=((90, "hip", 2), (-90, "hip", 2)), buttons=0, **kw):
    """loose shirt. collar: height in cm (0 none; 4.5 with fall for a turned-down one: collar=(3, 6)); open_: height down to which it is open in front; sleeve: share it reaches (rolled: .5 with cuff)"""
    fr = [("neck", 1.5 if open_ else .05), (open_, .3)] if open_ else None
    c = o.top(label, **cloth_kw(mt, "cotton"), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), sleeve=sleeve, arm=arm, neck=neck, front=fr, full=full, vents=list(vents or ()), cuts=rags(o, hem, ragged * 9, int(ragged * 7), seed, sleeve if ragged > .4 else None) if ragged else None, **kw)
    if collar:
        h, f = collar if np.ndim(collar) else (collar, 0)
        o.collar(c, h, fall=f, point=1.5 if f else 0, spread=.8 if f else .5)
    if cuff:
        o.cuffs(c, cuff, stuff(mt), out=.5, flare=.3)
    if buttons:
        o.row(c, 0, 10.5, "waist", buttons, "bone", .55)
    return c


def under(o, mt="cotton #c9bda0 dirt=.5", sleeve=.90, z=(7.0, 10.72), collar=3.0, open_=10.0, label="shirt", sag=.35):
    """shirt under a jacket, waistcoat or robe, close to the body and without simulation (a loose shirt() under a jacket() blows the sleeves up). sleeve: share of the arm (0 none); collar: cm of a small standing band, open_: height down to which the throat is bare"""
    zo = Z(open_)
    m = stuff(mt)
    t = o.tight(label, m, "trunk", z=z, thick=.28, sag=sag * .6, slits=dict(throat=lambda P: np.where(P[:, 0] > 0, (P[:, 2] - zo) * .32 - np.abs(P[:, 1]), -1)))
    if sleeve:
        o.tight(label, m, "arm", (0, sleeve), thick=.28, sag=sag)
    if collar:
        a = np.linspace(-150, 150, 40) + 180
        P = np.stack([-.10 + .60 * np.cos(np.radians(a)), .56 * np.sin(np.radians(a)), 10.80 + .10 * np.cos(np.radians(a - 180)) * -1], 1)
        o.lay(P, collar, m, thick=.3, lift=.25, tight=4, label=label)
    return t


def wrap(o, mt="trade", hem="knee", waist=8.0, ease=1.0, flare=5, full=(1.04, 1.22), end=26, side=22, roll=4.5, ragged=0, seed=0, label="wrap", split=False, dip=0.0, **kw):
    """cloth wound round the hips: trade cloth of Lunda and Katanga, the war cloth of the Ashanti, kikoi. end: cm of the pleated corner that hangs from the waist at angle side (0 none); roll: thickness of the rolled edge; dip: cm the hem hangs lower on the side of the end"""
    cuts = rags(o, hem, ragged * 9, int(ragged * 6), seed) if ragged else {}
    if dip:
        zh = Z(hem)
        cuts["hem"] = lambda P: zh + dip * CM * .5 * (1 - np.cos(np.radians(o.angle(P) - side))) - P[:, 2]
    ck = cloth_kw(mt)
    c = o.skirt(label, **ck, waist=waist, hem=hem, ease=ease, flare=flare, full=full, cuts=cuts or None, vents=[(0, "crotch", 5), (180, "crotch", 5)] if split else (), **kw)
    if end:
        o.hang(side, Z(waist) - .05, end, 9, ck["mat"], folds=4, depth=1.3, grow=1.7, seed=seed, sway=1.5, label=label)
    if roll:
        o.sash(Z(waist) - .02, roll * 1.7, ck["mat"], folds=3, depth=roll * .33, tilt=1.5, seed=seed, label=label)
    return c


def toga(o, mt="kente gold", shoulder=1, hem="calf", low=3.0, ease=2.5, flare=6, over=True, back=46, full=(1.08, 1.2, 1.32), seed=0, label="cloth", border=None, ragged=0, straight=.8, **kw):
    """the great cloth of the Ashanti and their neighbours (also trade cloth in Katanga, a blanket, a shamma): under the free arm, over one shoulder (1 = left), the end thrown back over it. over: folds on the shoulder; back: cm its end hangs down behind"""
    s, ck = shoulder, cloth_kw(mt)
    border = (border, 3, 9) if isinstance(border, str) else border
    kw = {**kw, "cuts": {**(kw.get("cuts") or {}), **(rags(o, hem, ragged * 9, int(ragged * 6), seed) if ragged else {})}}
    if border:
        zh = Z(hem)
        kw["areas"] = list(kw.get("areas", ())) + [(lambda P: np.maximum(zh + border[1] * CM - P[:, 2], P[:, 2] - (zh + (border[1] + border[2]) * CM)) if len(border) > 2 else P[:, 2] - (zh + border[1] * CM), stuff(border[0]))]
    c = o.mantle(label, ck["mat"], h=GRID, shoulder=s, hem=hem, low=low, ease=ease, flare=flare, full=full, fabric=ck["fabric"], bundle=2.6, straight=straight, **kw)
    if over:
        shoulder_folds(o, ck["mat"], s, seed=seed, label=label, border=(border[0], .22) if border else None, back=back)
    return c


def shoulder_folds(o, mt, side=1, y=1.0, front=8.3, back=30, width=(9, 13, 15, 16), n=6, seed=0, label="wrap", border=None, depth=1.1):
    """folds of cloth lying over one shoulder: from the breast (height front) up and down behind for back cm"""
    f = o.spot(20 * side, front)[0]
    zb = 10.2 - back * CM
    P = [f, o.spot(28 * side, 9.3)[0], (.55, y * side * 1.02, 10.35), (-.1, y * side * 1.05, 10.95), (-.9, y * side * 1.0, 10.25), o.spot(180 - 34 * side, 9.2)[0]]
    if zb < 8.9:
        P += [o.spot(180 - 32 * side, z)[0] for z in np.arange(8.6, zb, -.7)]
    return folds(o, P, width, n, depth, mt, seed=seed, label=label, border=border, ends=(.3, .8), shape=o.core)


def jacket(o, mt="wool #3a3530 wear=.6 dirt=.5", hem="seat", collar=(3.5, 6.5), lapel=True, pockets=True, buttons=4, trim=None, open_=2.0, sleeve=.95, facing=None, ragged=0, seed=0, label="jacket", ease=(2.5, 3, 3), arm=(2.4, 2.2, 1.9), braid=None, **kw):
    """an old European coat as traders sold them: open in front, turned collar, patch pockets"""
    c = o.top(label, **cloth_kw(mt, "wool"), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=.5, flare=4, front=[("neck", open_ * 1.2), ("waist", open_), (hem, open_ * 1.8)], full=(1.05, 1.07, 1.08), slack=(1.0, 1.05), sleeve=sleeve, arm=arm, neck=(8, 0),
              vents=[(180, "hip", 1.5)], cuts=rags(o, hem, ragged * 8, int(ragged * 5), seed, sleeve if ragged > .4 else None) if ragged else None, **kw)
    if collar:
        o.collar(c, collar[0], fall=collar[1], point=1.5, spread=1.4, mat=stuff(facing) if facing else None)
    s = stuff(facing or mt)
    if lapel:
        for q in (1, -1):
            o.flat(c, (q * (open_ + 1.2), q * (open_ + 1.0)), (q * (open_ + 2.0), q * 9.5), 9.2, 10.55, s, lift=.3)
    if pockets:
        for q in (1, -1):
            o.pocket(c, q * 11.5, "navel" if Z(hem) < 6.8 else "waist", 13, 13, 4.5, button=None)
    if buttons:
        o.row(c, -(open_ + 1.4), 9.2, 7.6, buttons, "horn", .9)
    if trim:
        o.trim(c, "front", stuff(trim), .7, inset=.1)
        o.trim(c, "hem", stuff(trim), .7, inset=.1)
    return c


def tunic(o, mt="cotton #a8905e dirt=.5", hem="seat", collar=(4, 5), pockets=4, buttons=6, button="brass", ragged=0, seed=0, label="tunic", ease=(2, 2, 2.5), sleeve=.96, arm=(2.6, 2.8, 2), epaulettes=False, cuff=0, cinch=("waist",), **kw):
    """khaki drill tunic of the 20th century (imperial guard, patriots, colonial cast-offs). ragged 0..1"""
    c = o.top(label, **cloth_kw(mt, "cotton"), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=.2, flare=5, front=[("neck", .08), (hem, .4)], full=(1.06, 1.14, 1.12), sleeve=sleeve, arm=arm, neck=(7.6, 0), cinch=cinch,
              cuts=rags(o, hem, ragged * 9, int(ragged * 7), seed, sleeve if ragged > .3 else None) if ragged else None, **kw)
    if collar:
        o.collar(c, collar[0], fall=collar[1], point=1.2)
    for z, y, w, h in ((9.55, 8.2, 11, 12), (7.55, 10.5, 14, 15))[:pockets // 2]:
        for q in (1, -1):
            o.pocket(c, q * y, z, w, h, 4.5, button=button, point=1.2)
    if buttons:
        o.row(c, -.3, 10.5, 7.5, buttons, button, .85)
    if epaulettes:
        for q in (1, -1):
            P = path([(.05, q * .78, 10.95), (0, q * 1.2, 10.75), (-.02, q * 1.68, 10.42)], 12)
            o.lace(c, P, stuff(mt), 4.0, thick=.3, lift=.15)
            o.buttons(c, P[1:2], button, .7, lift=.35)
    if cuff:
        o.cuffs(c, cuff, stuff(mt), out=.35, flare=.2)
    if ragged:
        patches(o, c, int(3 + ragged * 4), seed=seed)
    return c


# ================================================================ SOKOTO: Hausa and Fulani
def riga(o, mt=WHITE, stitching="#d9cda9", sleeves="folded", hem=1.75, ease=5.0, full=(1.14, 1.36), drum=True, panels=None, drop=55, ride=False, ragged=0, seed=0, label="riga", neck=8.5, slit=15, folds_=3, **kw):
    """babban riga, the great robe: a square of cloth as wide as the arms reach, open at the sides. sleeves "folded" on the shoulders, "down" to the hands, "half", or a share of the arm;
    stitching: colour of the embroidered knives, pocket and drum (None: plain); panels = (material, width cm): the robe is made of two colours (Dogarai); ride: parted in front and behind for a horseman"""
    a = dict(folded=.43, down=.93, half=.62).get(sleeves, sleeves)
    ck = cloth_kw(mt)
    cuts = {}
    zh = Z(hem)
    if ride:
        cuts["split"] = lambda P: np.minimum(6.2 - P[:, 2], (.03 + 5 * CM * np.clip((6.2 - P[:, 2]) / (6.2 - zh), 0, 1)) - np.abs(P[:, 1]))
    if ragged:
        cuts.update(rags(o, None, 0, int(ragged * 8), seed))
    ar = list(kw.pop("areas", ()))
    if panels:
        w = panels[1] * CM
        ar.append((lambda P: np.sin(np.pi * (P[:, 1] / w + .5 * (P[:, 0] > 0) + .25)) * w / np.pi, stuff(panels[0])))
    with behaves(o, ck["fabric"]):
        c = o.poncho(label, ck["mat"], h=GRID, hem=hem, arm=a, ease=ease, full=full, neck=neck, slit=slit, drop=drop, cuts=cuts, areas=ar, **kw)
    if stitching:
        stitch(o, c, "riga", -28, 28, 10.95 - 60 * CM, 10.95, stitching)
        o.trim(c, "neck", "cotton " + stitching, .8, inset=0)
        if drum:
            stitch(o, c, "drum", -18, 12, 7.9, 10.1, stitching, back=True)
    if sleeves == "folded" and folds_:
        for s in (1, -1):
            for j in range(folds_):
                y = 1.38 + j * .30
                P = [o.spot(48 * s, 8.75 + j * .1)[0] * (1, .9, 1) + (.1, 0, 0), (.62, s * (y - .02), 9.75 - j * .1), (.30, s * (y + .06), 10.45 - j * .16), (-.12, s * (y + .08), 10.68 - j * .2), (-.58, s * (y + .06), 10.3 - j * .16), (-.85, s * y, 9.5 - j * .1), o.spot(180 - 48 * s, 8.75 + j * .1)[0] * (1, .9, 1)]
                folds(o, P, (6, 8, 9, 9, 8, 6), 3, 1.1, ck["mat"], seed=seed + j + (s > 0) * 5, label=label, lift=.35, ends=(0, 0), trunk=False, wild=.7)
    return c


def kaftan(o, mt="cotton #cfc4a6", hem="calf", stitching="#e8dfc4", sleeve=.98, arm=(5, 6, 7), ease=(4, 5, 6), flare=12, ride=False, seed=0, label="kaftan", neck=(8, 13), full=(1.12, 1.18, 1.3), ragged=0, vents=True, **kw):
    """long gown with sleeves, worn alone or under the great robe: Hausa kaftan, jallabiya, kanzu, the Fulani boubou"""
    v = split(hem) if ride else [(90, "seat", 4), (-90, "seat", 4)] if vents else []
    c = o.top(label, **cloth_kw(mt), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=1, flare=flare, sleeve=sleeve, arm=arm, neck=neck, full=full, vents=v, cuts=rags(o, hem, ragged * 9, int(ragged * 6), seed) if ragged else None, **kw)
    if stitching:
        stitch(o, c, "neck", -18, 18, 10.95 - 44 * CM, 10.95, stitching)
        o.trim(c, "neck", "cotton " + stitching, .8, inset=0)
    return c


def tobe(o, mt=INDIGO, hem="shin", stitching="#c9bd98", rolled=True, ease=(6, 8, 9), flare=16, sleeve=.40, arm=(8, 12, 13), seed=0, label="tobe", ride=False, belt=None, **kw):
    """wide robe of Bornu and the Hausa states with the sleeves rolled up to the shoulders"""
    c = o.top(label, **cloth_kw(mt), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=1, flare=flare, sleeve=sleeve, arm=arm, neck=(9, 12), full=(1.2, 1.3, 1.42), slack=(1.03, 1.1), vents=split(hem) if ride else [(90, "seat", 6), (-90, "seat", 6)], cinch=("waist",) if belt else (), **kw)
    if rolled:
        for s in (1, -1):
            for side_ in c.edges("cuff", s)[:1]:
                folds(o, side_[0], 8, 3, 1.6, cloth_kw(mt)["mat"], seed=seed + s, label=label, closed=True, trunk=False, lift=.3, wild=.8)
    if stitching:
        stitch(o, c, "neck", -18, 18, 10.95 - 44 * CM, 10.95, stitching)
        o.trim(c, "neck", "cotton " + stitching, .8, inset=0)
    if belt:
        o.sash("waist", 9, stuff(belt), folds=5)
    return c


def wando(o, mt="cotton #d8ccb0", cuff="needle #d8ccb0 ink=#2c4a78", from_=.80, seat=7, crotch=7, length=.96, ankle=2.0, cord_=None, full=(1.2, 1.26), label="trousers", **kw):
    """Hausa drawstring trousers: immensely wide in the seat, narrow and embroidered at the ankle (for riders seat=4, crotch=2). cuff: material of the embroidered part from share from_ of the leg"""
    ar = [(o.below("leg", from_), stuff(cuff))] if cuff else []
    c = o.legs(label, **cloth_kw(mt), length=length, ease={0: seat, .3: seat * 1.2, .55: seat * 1.0, .78: seat * .45, length: ankle}, crotch=crotch, full=full, slack=1.10, seat=seat * .6, areas=ar, **kw)
    o.trim(c, "ends", "cotton #e0d6bc", .8, inset=0)
    if cord_:
        for a in (6, -9):
            o.cord([o.spot(a, z)[0] for z in (7.9, 7.4, 6.8, 6.3)], .35, cord_, label="cords")
    return c


def burnous(o, mt="wool #e4dac4", hem="shin", trim=None, hood=True, side=74, front=24, flare=20, ease=3.5, tassel_=None, seed=0, label="burnous", **kw):
    """hooded cloak of the emirs' horsemen (alkyabba): falls from both shoulders, the hood lies on the back"""
    ck = cloth_kw(mt, "wool")
    with behaves(o, ck["fabric"]):
        c = o.cape(label, ck["mat"], h=GRID, hem=hem, side=side, front=front, ease=ease, flare=flare, full=(1.08, 1.42), **kw)
    if trim:
        o.trim(c, "front", stuff(trim), 1.6)
        o.trim(c, "hem", stuff(trim), 1.6)
    if hood:
        hood_down(o, mt, trim, seed=seed, label=label)
    if tassel_:
        tassel_ = hair_of(tassel_) if tassel_[0] != "#" else tassel_
        hang_on(o, [tassel(9, 1.0, "strand " + tassel_, "wool " + tassel_)], *o.spot([0, 0], [10.2, 10.1]), at=[0])
    return c


def hood_down(o, mt, trim=None, w=26, h=30, seed=0, label="cape"):
    """a hood lying on the back: a flat pocket with a fold round its mouth"""
    ck = cloth_kw(mt, "wool")
    n, m = 22, 30
    t, u = np.linspace(0, 1, n), np.linspace(-1, 1, m)
    z = 10.75 - t * h * CM
    half = w / 2 * CM * np.interp(t, (0, .12, .35, .6, .85, 1), (.78, 1, 1.0, .78, .40, .03))
    A = np.arcsin(np.clip(u[None] * half[:, None] / 1.62, -1, 1))
    P, N = o.spot(180 - np.degrees(A), np.repeat(z[:, None], m, 1))
    N = unit(N * .6 + np.array([-1, 0, 0.]))
    bulge = (np.sin(np.pi * np.clip(t, 0, 1)) ** .7)[:, None] * (1 - np.abs(u[None]) ** 3) * 3.2 + .8 + .5 * wob(u[None] * 5 + t[:, None] * 6, seed) * np.sin(np.pi * t)[:, None]
    V = P + N * (bulge * CM)[..., None]
    g = grid(V, mat=ck["mat"])
    g = g if (g.normals() * N.reshape(-1, 3)).sum() > 0 else g.flip()
    g = o.weights(thicken(g, .35 * CM, 0), smooth=4)
    o.layer(g, label, None, False, grow=True)
    k = 26                                                      # the mouth: a thick rolled fold round the neck
    a = np.linspace(-150, 150, k)
    E = [(.12 + .95 * math.cos(math.radians(180 - x)) * (1 if abs(x) < 100 else .9), .98 * math.sin(math.radians(180 - x)), 10.78 + .16 * math.cos(math.radians(x)) - .55 * max(0, abs(x) - 95) / 55) for x in a]
    folds(o, E, (4, 7, 9, 7, 4), 3, 2.0, ck["mat"], seed=seed, label=label, lift=.4, ends=(.2, .2), wild=.8)
    if trim:
        o.cord(E, .35, stuff(trim), True, False, 2.0, "trim")


def fulani_tunic(o, mt="fugu white", hem="crotch", stitching="#3a4a6a", sleeve=.16, ease=(5, 6, 7), flare=10, apron_=None, seed=0, label="tunic", ragged=0, **kw):
    """herdsman's short tunic of narrow handwoven strips, hardly any sleeves, open at the sides; apron_: a leather loin apron below"""
    if apron_:
        flaps(o, [dict(at=0, width=34, hem=5.2, mat=apron_, corner=4), dict(at=180, width=42, hem=4.8, mat=apron_, corner=5)], fur_=0, waist=7.6)
    c = o.top(label, **cloth_kw(mt), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=1, flare=flare, sleeve=sleeve, arm=(7, 9, 9), neck=(8.5, 9), full=(1.1, 1.15, 1.25), vents=[(90, "waist", 3), (-90, "waist", 3)], cuts=rags(o, hem, ragged * 8, int(ragged * 5), seed) if ragged else None, **kw)
    if stitching:
        o.trim(c, "neck", "cotton " + stitching, 1.2, inset=0)
        o.trim(c, "hem", "cotton " + stitching, .7, inset=.4)
    return c


def baldric(o, side=1, colors=("wool #8f211c", "wool #2f6a3c"), low=-78, z=7.1, tassels=2, cords=3, mt=None, width=5, charms=0, over=.95, seed=0):
    """sling of a Hausa sword: thick wool cords with tassels, or a leather strap (mt); charms: leather cases on it. Returns places and normals (hang the scabbard with o.put near angle low, height z)"""
    P = over_shoulder(o, side, low, z, over)
    if mt:
        _, Q, N = o.sling(side, low, Z(z), width, stuff(mt), over=over, label="baldric")
    else:
        Q0, N0, T, S = o.lineup(P, .5, True, 6, shape=o.core)
        for i in range(cords):
            o.cord(Q0 + S * (i - (cords - 1) / 2) * 1.25 * CM, .62, colors[i % len(colors)], True, True, .1, "baldric", tight=3, shape=o.core)
        Q, N = o.lineup(P, 1.2, True, 4, shape=o.core)[:2]
    if tassels:
        i = np.argsort(np.linalg.norm(Q - o.spot(low * .75, Z(z) + .3)[0], axis=1))[:1]
        a = i[0] / len(Q)
        hang_on(o, [tassel(15, 1.3, "strand " + colors[k % len(colors)].split()[-1], colors[(k + 1) % len(colors)], seed=k, n=46) for k in range(tassels)], Q, N, [(a + (k - (tassels - 1) / 2) * .035) % 1 for k in range(tassels)], label="tassels")
    if charms:
        r = RNG(seed)
        front = np.nonzero(N[:, 0] > .3)[0] / len(Q)
        hang_on(o, [charm("packet", r, scale=.9) for _ in range(charms)], Q, N, front[np.linspace(4, len(front) - 5, charms).astype(int)], label="charms")
    return Q, N


@kind("quilt")
def m_lifida(name, c="#b6452f", c2="#d8c08a", c3="#2f4a6a", style="lozenge", size=1.0, seed=0, dirt=.3, **kw):
    """quilted horse armour cloth: coloured cotton in patterns, stitched in small squares over kapok"""
    def draw():
        k = Ink(24, 24, c, 12)
        if style == "lozenge":
            for i in range(3):
                for j in range(3):
                    x, y = i * 8 + 4, j * 8 + 4
                    k.poly([(x - 4, y), (x, y + 4), (x + 4, y), (x, y - 4)], c2)
                    k.poly([(x - 2.2, y), (x, y + 2.2), (x + 2.2, y), (x, y - 2.2)], (c3, c)[(i + j) % 2])
        elif style == "checks":
            for i in range(4):
                for j in range(4):
                    k.rect(i * 6, j * 6, i * 6 + 6, j * 6 + 6, (c, c2, c3, c2)[(i + 2 * j) % 4])
        elif style == "stripes":
            for i in range(4):
                k.rect(i * 6, -1, i * 6 + 6, 25, (c, c2, c3, c2)[i])
        return k.threads(.08, 1)
    key = "lifida %s %s %s %s" % (style, c, c2, c3)
    n = mat.Net(name)
    im = pelt_image(key, 24, 24, draw)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image = im
    n.t.links.new(n.uv(13.46 / 24 / size), t.inputs[0])
    q = 13.46 / 4 * 3.1416
    s = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1.0, .785)), n.put("ShaderNodeSeparateXYZ", None, 1, Vector=n.uv(1.0, .785))
    a, b = (n.math("ABSOLUTE", n.math("SINE", mul(n, x, q))) for x in s)
    h = n.math("POWER", n.math("MINIMUM", a, b), .45)
    col = times(n, t.outputs[0], n.ramp(h, .1, .6, .45, 1.05))
    return textile(n, col, extra=mul(n, h, 2.4), dirt=dirt, rough=.9, **kw)


def lifida(o, mt="lifida lozenge", hem="calf", sleeve=.93, collar=8, ease=(3.5, 4.5, 5), arm=(3.5, 4, 4), flare=12, trim="cotton #7a1f1c", ride=True, label="lifida", **kw):
    """quilted coat of a heavy horseman of Bornu, Sokoto, Mossi and Mamprusi: stiff as a mattress, high collar, open in front"""
    c = o.top(label, stuff(mt), h=GRID, fabric="quilt", hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=.8, flare=flare, sleeve=sleeve, arm=arm, neck=(8.5, 0), full=(1.03, 1.06, 1.08), slack=(1.0, 1.03), thick=1.0,
              front=[("neck", .1), ("seat", .4), (hem, 6 if ride else 2)], vents=[(180, "crotch", 6)] if ride else (), **kw)
    if collar:
        o.collar(c, collar, thick=.9, lean=.05, spread=.6)
    for e in ("front", "hem", "cuff"):
        o.trim(c, e, stuff(trim), 1.4, inset=0)
    for k in range(5):                                          # ties across the breast
        B = o.front(c, np.linspace(-3.4, 3.4, 9) * CM, 10.0 - k * .62 + 0 * np.linspace(0, 1, 9))
        o.lace(c, B, stuff(trim), .9, lift=.2)
    return c


# ================================================================ ASHANTI and the northern savanna
def smock(o, mt="fugu blue", hem="seat", stitching="#e4dccb", sleeve=.42, ease=(4, 6, 9), flare=20, arm=(6, 8, 10), full=(1.10, 1.16, 1.5), ride=False, seed=0, ragged=0, label="smock", neck=(8.5, 8), turn=True, **kw):
    """fugu, the wide northern smock of handwoven strips: flaring skirts, short wide sleeves (stripes run round the arm), needlework at the neck"""
    ck = cloth_kw(mt, "canvas")
    ar = list(kw.pop("areas", ()))
    if turn and mt.split()[0] == "fugu":
        ar.append((lambda P: .5 - o.b.arm(P), stuff(mt + " turn=90")))
    c = o.top(label, **ck, hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=1, flare=flare, sleeve=sleeve, arm=arm, neck=neck, full=full, slack=(1.0, 1.04), areas=ar, vents=split(hem) if ride else (),
              cuts=rags(o, hem, ragged * 8, int(ragged * 5), seed) if ragged else None, **kw)
    if stitching:
        stitch(o, c, "neck", -14, 14, 10.95 - 34 * CM, 10.95, stitching)
        o.trim(c, "neck", "cotton " + stitching, 1.0, inset=0)
        o.trim(c, "hem", "cotton " + stitching, .6, inset=.5)
    return c


def batakari(o, mt="cotton #7d5a34 dirt=.7 wear=.4", hem="seat", gap=6.2, silver=.12, metal="silver", mix=dict(packet=7, tube=2, horn=1.1, cowrie=.6), mats=("leather #5a2f1c wear=.6", "leather #33201a wear=.5", "leather #7a2c1c wear=.6"), scale=1.0, tails_=0, seed=0, label="batakari", sleeve=.40, flare=14, bare=False, **kw):
    """war smock of the Ashanti captains: a stained northern smock covered with leather and silver charms. gap: cm between them (5 = scales, 9 = scattered); tails_: number of horse or cow tails; bare: without the smock (returns None)"""
    c = o.top(label, **cloth_kw(mt, "canvas"), hem=hem, ease=dict(chest=3.5, waist=5, hip=7), straight=1, flare=flare, sleeve=sleeve, arm=(5, 7, 8), neck=(8.5, 7), full=(1.06, 1.12, 1.3), slack=(1.0, 1.03), **kw)
    zn = 10.5
    amulets(o, c, gap, lambda P: np.minimum(zn - P[:, 2], np.where(o.is_arm(P), sleeve - .05 - o.limb_place(P, "arm")[0], P[:, 2] - Z(hem) - .25)) * 10 + (np.hypot(P[:, 0], P[:, 1]) > .75) * .5 - .25, mix, mats, silver, metal, scale, seed=seed)
    o.trim(c, "neck", "leather #4a2418", 1.4, inset=0)
    o.trim(c, "hem", "leather #4a2418", 1.2, inset=0)
    for e in c.edges("cuff", n=.12):
        P, N = e[0], e[1]
        o.layer(strands(P + N * .5 * CM, N * .3 + unit(np.stack([0 * P[:, 1], np.sign(P[:, 1]), -1 + 0 * P[:, 1]], 1)), 5, N, w=.5, seg=2, W=o._from(c, P), mt="strand #5a2f1c", taper=.7, seed=seed), "fringe", None, False, grow=False)
    if tails_:
        a = np.linspace(-60, 60, tails_)
        tails(o, a, 7.9, 24, 1.5, "strand #d9cfb8", None, 60, 7, seed)
    return c


def neck_charms(o, drop=14, items=None, n=5, seed=0, mt="leather #2a1a12", r=.25, wide=1.0, mats=("leather #5a2f1c wear=.6", "leather #7a2c1c wear=.6", "leather #33201a wear=.5"), silver=.1, metal="silver", kinds=None, spread_=None, label="charms"):
    """a cord round the neck with charms on it: items = list of parts in cm, or n by chance; kinds = names in turn, see charm()"""
    r_ = RNG(seed)
    P = neck_line(o, drop)
    Q, N = string_of(o, P, r, mt)
    items = items or [charm(kinds[i % len(kinds)] if kinds else "", r_, mats, silver, .9, metal) for i in range(n)]
    w = spread_ or min(.16, .02 * len(items))
    hang_on(o, items, Q, N, (np.linspace(-w, w, len(items)) if len(items) > 1 else np.zeros(1)) % 1.0, seed=seed, label=label)
    return Q, N


def ntoa(o, z="waist", n=9, mt="leather #4a2a18 wear=.6", box="wood #6b4326 wear=.5", metal="gold", knives=0, back=False, width=5, charms=2, seed=0, tilt=1.5):
    """Ashanti cartridge belt: small wooden boxes with lids for measured charges, side by side on a leather belt, plates of gold, brass or shell between"""
    p, P, N = o.belt(z, width, stuff(mt), tilt=tilt, thick=.5)
    b = lathe([(0, -3.6), (1.05, -3.6), (1.2, -3.3), (1.2, .6), (1.32, .7), (1.32, 1.9), (.9, 2.3), (0, 2.35)], 10, box).move(1.25, 0, 0)
    b = b + lathe([(1.24, -1.6), (1.34, -1.5), (1.34, -1.0), (1.24, -.9)], 10, metal).move(1.25, 0, 0) + tube([(0, 0, 2.2), (.9, 0, 3.0), (1.25, 0, 2.2)], .14, 5, "leather #2a1a12")
    a = np.linspace(.5, 1.5, n * (2 if back else 1) + 1)[:-1] if back else np.linspace(-.17, .17, n)
    at = (a + .5) % 1.0
    hang_on(o, [b] * len(at), P + N * 0, N, at, lean=.03, label="cartridges", trunk=True)
    if metal and not back:
        hang_on(o, [disc(1.9, metal, 10, .8).move(0, 0, 2.2)] * 2, P, N, [(.5 - .22) % 1, (.5 + .22) % 1], label="ornament")
    if charms:
        r = RNG(seed)
        hang_on(o, [charm("", r) for _ in range(charms * 2)], P, N, [(.5 + s * (.27 + .05 * k)) % 1 for k in range(charms) for s in (1, -1)], label="charms")
    return P, N


def gold(o, what="disc beads arms legs", mt="gold", r=4.2, drop=16, seed=0):
    """Ashanti gold: breast disc on a white cord, strings of nuggets and beads, heavy bracelets, knee and ankle strings"""
    w = what.split()
    if "disc" in w:
        neck_charms(o, drop, [disc(r, mt)], r=.28, mt="cotton #e6dfcf")
    if "beads" in w:
        o.beads(neck_line(o, 7), .55, mt, 1.15, mats=[mt, mt, "coral #7a2a1c", mt, "glass_ #2a4a7a" if 0 else "turquoise #2f5a7a"], shape=o.core)
        o.beads(neck_line(o, 10), .42, mt, 1.1, mats=[mt, "pearl #e8dcc0"], shape=o.core)
    if "arms" in w:
        for s, l in (("LArm", (.86, .95)), ("RArm", (.90, .95))):
            rings(o, s, l, 3 if s[0] == "L" else 2, .62, mt, seed=seed, sides=10)
            rings(o, s, (.40, .43), 2, .35, mt, seed=seed)
    if "legs" in w:
        for s in ("LLeg", "RLeg"):
            rings(o, s, (.545, .56), 2, .38, mt, seed=seed)
            rings(o, s, (.93, .96), 2, .40, mt, seed=seed)


def zouave(o, jacket_="wool #22305a", trousers="wool #22305a", sash="wool #9a1f22", braid="wool #b3282a", vest="wool #22305a", length=.60, sleeve=.93, piping=None, label="jacket"):
    """dress of the Hausa Force and the first colonial regiments: short open jacket edged with braid, closed vest, wide trousers gathered below the knee, sash. Returns jacket, trousers"""
    t = o.legs("trousers", **cloth_kw(trousers, "wool"), length=length, ease={0: 5, .25: 7, .45: 8, .54: 4.5, length: .8}, crotch=7, full=(1.15, 1.28), slack=1.16, seat=4)
    o.trim(t, "ends", stuff(braid), 1.2, inset=0)
    v = o.tight("vest", stuff(vest), limb="trunk", z=(7.5, 10.72), thick=.35)
    o.lace_row = None
    s = o.sash("waist", 13, stuff(sash), folds=6, tilt=1)
    c = o.top(label, **cloth_kw(jacket_, "wool"), hem=8.0, ease=dict(chest=1.8, waist=2.2, hip=2.5), straight=.6, front=[("neck", 3.2), ("chest", 5.5), ("rib", 7.5), (8.35, 12), (8.0, 17)], full=(1.03, 1.10, 1.03), slack=(1.0, 1.06), sleeve=sleeve, arm=(2.4, 2.6, 3), neck=(8, 0))
    for e in ("front", "hem", "cuff", "neck"):
        o.trim(c, e, stuff(braid), 1.1, inset=.2)
    for q in (1, -1):                                           # tombeau: the loop on each side of the breast
        a = np.linspace(-.35, 5.2, 18)
        y, z = q * (9.2 + 2.6 * np.sin(a)) * CM, 9.25 + (3.4 * np.cos(a) - np.clip(a - 3.6, 0, 9) * 2.2) * CM
        o.lace(c, o.front(c, y, z), stuff(braid), .7)
        for w in (.32,):
            B = o.on_arm(c, .90 - .10 * (1 - np.abs(np.linspace(-1, 1, 13))), 90 + np.linspace(-70, 70, 13), q)
            o.lace(c, B, stuff(braid), .8)
    return c, t


def bodice(o, mt="kente blue", z=(9.35, 5.0), label="cloth", split=False, end=20, **kw):
    """woman's cloth wound round the breast under the arms"""
    c = o.skirt(label, **cloth_kw(mt), waist=z[0], hem=z[1], ease=.7, flare=5, full=(1.02, 1.2), **kw)
    o.sash(z[0] - .1, 7, cloth_kw(mt)["mat"], folds=3, depth=1.0, seed=2, label=label)
    if end:
        o.hang(26, z[0] - .15, end, 7, cloth_kw(mt)["mat"], folds=3, depth=1.0, label=label)
    return c


# ================================================================ ETHIOPIA
SHAMMA = "cotton #e9e3d4 wear=.1"


def qemis(o, mt=SHAMMA, hem="thigh", collar=3.2, sleeve=.98, stitching=None, ragged=0, seed=0, label="shirt", ease=(3, 3.5, 4), arm=(3.5, 3.5, 1.2), **kw):
    """Ethiopian shirt: white cotton to the thigh or knee, tight wrists, small standing collar"""
    c = o.top(label, **cloth_kw(mt), hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=.7, flare=6, sleeve=sleeve, arm=arm, neck=(7.4, 0), front=[("neck", .12), ("chest", .05), (9.3, .0)], full=(1.12, 1.2, 1.2), slack=(1.02, 1.10), vents=[(90, "seat", 2), (-90, "seat", 2)],
              cuts=rags(o, hem, ragged * 9, int(ragged * 6), seed, sleeve if ragged > .5 else None) if ragged else None, **kw)
    if collar:
        o.collar(c, collar)
    if stitching:
        o.trim(c, "front", "cotton " + stitching, 1.2)
        o.trim(c, "hem", "cotton " + stitching, 1.0)
    return c


def suri(o, mt=SHAMMA, length=.98, seat=6, crotch=9, label="trousers", ragged=0, seed=0, **kw):
    """Ethiopian trousers: wide to the knee like jodhpurs, close-fitting and wrinkled on the shin; short ones with length=.6"""
    if length < .75:
        e = {0: seat, .3: seat * 1.1, .5: seat * .8, length: 3.5}
    else:
        e = {0: seat, .25: seat * 1.25, .42: seat * .95, .53: 2.4, .62: .9, 1: .6}
    c = o.legs(label, **cloth_kw(mt), length=length, ease=e, crotch=crotch, full=(1.2, 1.26), slack=1.12, seat=seat * .7, **kw)
    if ragged:
        patches(o, c, 1 + int(ragged * 6), seed=seed)
    return c


def shamma(o, style="toga", mt=SHAMMA, border="cotton #9c2420", band=(3, 9), hem=4.4, shoulder=1, seed=0, label="shamma", ragged=0, back=52, **kw):
    """the white cotton cloth of Ethiopia with its coloured band (tilet). styles:
    toga      round the body under the free arm, both ends over one shoulder
    shawl     over both shoulders and arms, one end thrown across (cold, court, travel)
    war       wound round the waist, the end drawn across the breast over one shoulder: arms free
    crossed   two ends crossing on the breast over bare skin, wrapped round the hips (Afar and lowland men)
    waist     wrapped round the hips only"""
    ck = cloth_kw(mt)
    zh = Z(hem)
    m = ck["mat"]
    bd = (border, *band) if border else None
    ar = [(lambda P: np.maximum(zh + band[0] * CM - P[:, 2], P[:, 2] - (zh + band[1] * CM)), stuff(border))] if border else []
    if style == "toga":
        return toga(o, mt, shoulder, hem, 1.5, 3.0, 6, back=back, border=bd, seed=seed, label=label, ragged=ragged, **kw)
    if style == "shawl":
        with behaves(o, ck["fabric"]):
            c = o.poncho(label, m, h=GRID, hem=hem, arm=.60, ease=3.5, full=(1.14, 1.3), neck=9.5, slit=0, drop=34, areas=ar, cuts=rags(o, None, 0, int(ragged * 6), seed) if ragged else None, **kw)
        s = shoulder
        P = [(-.75, -s * 1.15, 10.3), (-.1, -s * 1.25, 10.8), (.75, -s * .95, 10.2), (1.35, -s * .25, 9.55), (1.3, s * .65, 9.9), (.7, s * 1.1, 10.55), (-.05, s * 1.25, 10.95), (-.9, s * 1.1, 10.2)] + [o.spot(180 - 38 * s, z)[0] for z in np.arange(9.4, 10.2 - back * CM, -.7)]
        folds(o, P, (10, 14, 17, 18, 16, 16), 7, 1.5, m, seed=seed, label=label, border=(border, .2) if border else None, ends=(.2, .7), trunk=False)
        return c
    if style == "waist":
        return wrap(o, mt, hem, 8.1, 1.5, 6, (1.05, 1.25), 34, 24, 5, ragged, seed, label, areas=ar, **kw)
    s = shoulder
    if style == "war":
        c = o.sash("waist", 17, m, folds=8, depth=1.5, tilt=-1, seed=seed, label=label, lift=.4)
        f = [o.spot(-62 * s, 8.15)[0], o.spot(-30 * s, 8.75)[0], o.spot(4 * s, 9.45)[0], (.95, s * .72, 10.2), (.1, s * 1.0, 10.98), (-.85, s * .85, 10.3), o.spot(180 - 14 * s, 9.3)[0], o.spot(180 + 22 * s, 8.6)[0], o.spot(180 + 55 * s, 8.1)[0]]
        folds(o, f, (9, 11, 12, 11, 12, 10), 6, 1.2, m, seed=seed + 1, label=label, border=(border, .22) if border else None, ends=(.3, .3), shape=o.core)
        o.hang(70 * s, 8.0, 40, 11, m, folds=4, depth=1.3, grow=1.5, seed=seed, label=label, fringe=3)
        return c
    c = wrap(o, mt, hem, 8.1, 1.2, 6, (1.05, 1.25), 0, 24, 0, ragged, seed, label, areas=ar, **kw)      # crossed
    o.sash("waist", 11, m, folds=6, depth=1.2, seed=seed, label=label)
    for k, q in enumerate((-s, s)):
        f = [o.spot(-58 * q, 8.2)[0], o.spot(-28 * q, 8.9)[0], o.spot(3 * q, 9.35)[0], (1.05, q * .75, 10.05), (.15, q * 1.12, 10.9), (-.85, q * .95, 10.3), o.spot(180 - 20 * q, 9.3)[0], o.spot(180 + 10 * q, 8.6)[0], o.spot(180 + 40 * q, 8.1)[0]]
        folds(o, f, (9, 12, 14, 14, 13, 10), 7, 1.3, m, seed=seed + 2 + k, label=label, border=(border, .16) if border else None, ends=(.3, .3), shape=o.core)
    return c


def lembd(o, style="velvet", mt=None, trim="silver", hem=None, tongues=(-152, -118, -84, -50, 50, 84, 118, 152, 180), tongue=(9, 34), lining="cotton #8a1f22", seed=0, label="lembd", bosses=True, mane="#6b4422", **kw):
    """war cape of the Ethiopian nobles: a short cape over the shoulders with long points like the legs of a skin. styles: velvet (silver or gold work), lion (mane), sheep (black fleece).
    tongues: angles of the points; tongue = (width, length) cm"""
    style_ = style
    mt = mt or dict(velvet="lembd #4a1420 ink=%s" % ("#d9aa4a" if trim == "gold" else "#d8d2c2"), lion="beast #9a6a38", sheep="beast #1b1715 long=.6")[style_]
    zb = Z(hem) if hem is not None else 8.75
    zl = zb - tongue[1] * CM
    w = tongue[0] * CM / 2

    def points(P):
        a = np.degrees(np.arctan2(P[:, 1], P[:, 0] - .05))
        d = np.min([np.abs((a - t + 180) % 360 - 180) for t in tongues], 0)
        y = np.radians(d) * 1.75
        t = np.clip((zb - P[:, 2]) / (zb - zl), 0, 1.3)
        tip = np.clip((zl + 1.8 * w - P[:, 2]) / (1.8 * w), 0, 1)
        return np.minimum(zb + .25 * np.sin(y * 2) - P[:, 2], np.maximum(y - w * (1.12 - .25 * t) * np.sqrt(np.clip(1 - tip ** 2, 0, 1)), zl - P[:, 2]))
    with behaves(o, "velvet" if style_ == "velvet" else "suede"):
        c = o.cape(label, stuff(mt), h=GRID, hem=zl, side=58, front=20, ease=3.0, flare=9, full=(1.04, 1.12), cuts=dict(hem=points), thick=.45, **kw)
    if lining:
        lined(o, c, lining if style_ == "velvet" else "suede #a98a62")
    if style_ == "velvet":
        o.trim(c, "hem", stuff(trim), 1.1, inset=.1)
        o.trim(c, "front", stuff(trim), 1.3, inset=.1)
        if bosses:
            B = places(c, 11, seed, lambda P: 10.2 - P[:, 2])
            sew(o, c, [disc(1.9, trim, 12, .9, False), disc(1.5, trim, 8, .8, False)], B, label="bosses")
            T = np.radians(np.asarray(tongues, float))
            X = np.stack([.05 + 1.75 * np.cos(T), 1.75 * np.sin(T), np.full(len(T), zl + 2.2 * CM)], 1)
            sew(o, c, [disc(1.6, trim, 10, .8, False) + bell(1.3, trim).move(0, 0, -1.6)], X, label="bosses", turn=2)
    elif style_ == "lion":
        lm = lambda B: np.interp(B[:, 2], (zl, zb, 9.8, 10.6), (4, 12, 17, 13))
        fur(o, c, lm, 5200, "strand %s rough=.5" % mane, tip="#3a2414", lift=.38, w=.34, seg=4, lock=9, clump=.65, seed=seed, whirl=.35, flow=lambda B: np.stack([.3 * np.sign(B[:, 0]), .35 * B[:, 1], -1 + 0 * B[:, 1]], 1), fall=.5)
        fur(o, c, lambda B: lm(B) * .8, 2600, "strand #a87a42 rough=.5", lift=.45, w=.32, seg=4, lock=9, clump=.6, seed=seed + 5, whirl=.4, fall=.5)
    else:
        fur(o, c, 5, 6000, "strand #1d1816", lift=.55, w=.34, seg=3, lock=8, clump=.8, wave=.14, freq=1.6, seed=seed, whirl=.8, fall=.3)
    hang_on(o, [disc(2.4, trim, 12)], *(np.asarray(q).reshape(-1, 3) for q in o.spot([0], [10.35])), at=[0], label="clasp")
    return c


def bernos(o, mt="wool #1c1a1b", hem="shin", trim=None, side=62, peak=True, seed=0, label="bernos", **kw):
    """black or dark blue cloak of the Shoan officers, closed at the neck, with a small standing point on the right shoulder"""
    ck = cloth_kw(mt, "wool")
    with behaves(o, ck["fabric"]):
        c = o.cape(label, ck["mat"], h=GRID, hem=hem, side=side, front=16, ease=3.5, flare=20, full=(1.06, 1.38), **kw)
    if trim:
        o.trim(c, "front", stuff(trim), 1.4)
        o.trim(c, "hem", stuff(trim), 1.2)
    if peak:
        t = np.linspace(0, 1, 8)
        q = tube(np.stack([-.2 * t, -t * 1.5, t * 11], 1), np.interp(t, (0, .5, 1), (4.2, 2.4, .5)), 14, ck["mat"], ry=2.2)
        q = q + tube(np.stack([-.2 * t, -t * 1.5, t * 11 + .4], 1)[-3:], (.7, .6, .4), 8, stuff(trim or mt))
        q = o.weights(q.scale(CM).rot("x", 18).move(-.15, -1.25, 10.62), smooth=0, at=np.repeat([[-.1, -1.2, 10.6]], 1, 0), rigid=True)
        o.layer(q, label, None, False, grow=False)
    return c


def cartridge_belt(o, z="waist", n=30, style="loops", mt="leather #4a2c1a wear=.6", width=6.5, span=.33, tilt=0, metal="brass", label="belt"):
    """belt of rounds. styles: loops (single rounds side by side), pouches (small leather boxes, European make), wide (red leather belt of Adwa with two rows). span: share of the belt that is filled"""
    p, P, N = o.belt(z, width, stuff(mt), tilt=tilt, thick=.45, label=label)
    if style == "pouches":
        k = max(4, n // 5)
        b = packet(6.6, 7.2, 3.0, mt, loop=0).move(0, 0, 3.4) + packet(6.9, 3.2, 3.5, mt, loop=0).move(.2, 0, 3.6) + ball(.4, metal, 8).move(3.6, 0, 1.0)
        hang_on(o, [b] * k, P, N, (np.linspace(.5 - span, .5 + span, k)) % 1, lean=0, label="pouches")
    else:
        hang_on(o, [cartridge(7.4)] * n, P, N, np.linspace(.5 - span, .5 + span, n) % 1, lean=.02, label="cartridges")
        for d in (-1.0, 1.2):
            T = np.gradient(P, axis=0)
            U = unit(np.cross(N, T)) * (1 if np.cross(N, T)[0, 2] > 0 else -1)
            i = np.arange(int(len(P) * (.5 - span)), int(len(P) * (.5 + span)) + 1)
            Q = P[i] + N[i] * 1.32 * CM + U[i] * d * CM
            g = tube(Q, .16, 6, stuff(mt), ry=.05) if 0 else grid(np.stack([Q - U[i] * .5 * CM, Q + N[i] * .1 * CM, Q + U[i] * .5 * CM], 1), mat=stuff(mt))
            g = g if (g.normals() * np.repeat(N[i], 3, 0)).sum() > 0 else g.flip()
            g = o.weights(g, smooth=0)
            o.layer(g, "cartridges", None, False, grow=False)
    if style != "pouches":
        hang_on(o, [box(.5, 5.2, 5.0, metal, .12).move(.3, 0, 0) + box(.8, 3.4, 3.2, stuff(mt), .1).move(.3, 0, 0)], P, N, [.5 + span + .04 if span < .44 else .0], lean=0, label="buckle")
    return P, N


def bandolier(o, side=1, n=26, style="loops", mt="leather #4a2c1a wear=.6", low=-78, z=7.6, width=6, over=.9, metal="brass", label="bandolier"):
    """cross-belt full of rounds, or with pouches on the breast"""
    p, P, N = o.sling(side, low, Z(z), width, stuff(mt), over=over, label=label)
    f = np.nonzero(N[:, 0] > .15)[0]
    if style == "loops":
        o.string(cartridge(7.4), P, N, 1, 0, 0, label="cartridges") if 0 else None
        T = unit(np.gradient(P, axis=0))
        W = weights_at(o, P, True)
        q = []
        for k in np.linspace(f[2], f[-3], n).astype(int):
            x = N[k]
            z_ = T[k] if T[k][2] > 0 else -T[k]
            y = unit(np.cross(z_, x))
            up = np.cross(x, z_) * (1 if np.cross(x, z_)[2] > 0 else -1)
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = np.stack([x, np.cross(up, x), up], 1), P[k]
            q.append(cartridge(7.0).scale(CM).xf(m).skin({b: float(v[k]) for b, v in W.items() if v[k] > .02}))
        o.layer(join(q), "cartridges", None, False, grow=False)
    else:
        k = max(3, n // 6)
        b = packet(6.6, 7.4, 3.0, mt, loop=0).move(0, 0, 3.6) + packet(6.9, 3.2, 3.5, mt, loop=0).move(.2, 0, 3.8) + ball(.4, metal, 8).move(3.6, 0, 1.2)
        hang_on(o, [b] * k, P, N, f[np.linspace(6, len(f) - 7, k).astype(int)] / len(P), lean=0, label="pouches")
    return P, N


def mane_shoulders(o, mt="strand #7a5230 rough=.5", tip="#3a2414", length=9, seed=0):
    """lion mane worn on the shoulders by the officers of the Imperial Guard"""
    for s in (1, -1):
        a = np.linspace(-100, 100, 60)
        P, N = [], []
        for t in (.0, .05, .10):
            p, d = o.ring_out(o.arm_axis(), [t], 90 + a * .8, s)
            P.append(p[0]), N.append(d[0])
        P, N = np.concatenate(P), np.concatenate(N)
        i = np.repeat(np.arange(len(P)), 14)
        r = RNG(seed)
        d = unit(N[i] * .7 + np.array([0, s * .35, -.35]) + r.normal(0, .28, (len(i), 3)))
        p = strands(P[i] + r.normal(0, .5 * CM, (len(i), 3)), d, length * r.uniform(.6, 1.15, len(i)), N[i], w=.3, seg=4, fall=.45, lock=7, clump=.5, mt=mt + " tip=" + tip, seed=seed, W=pick(weights_at(o, P), i))
        o.layer(p, "mane", None, False, grow=False)


# ================================================================ LUNDA, Chokwe, Luba, Kongo
BEADS = ("lacquer #a3261f rough=.3", "shell #e9e3d2", "lacquer #1f3f7a rough=.3", "lacquer #15110f rough=.3", "lacquer #c9992f rough=.3")


def beads(o, P, r=.35, mats=BEADS, run=9, closed=True, gap=1.04, seg=6, label="beads", long=1.0, shape=None):
    """string of small glass beads along points on the body, light in faces; mats in turn, run beads of each; long > 1: tubes"""
    Q, N, T, S = o.lineup(P, r, closed, 14, r * 2 * gap * long * CM, shape or o.core)
    b = {m: ball(r * CM, m, seg, (long, 1, 1)) for m in mats}
    q = []
    for i, (p, n, t) in enumerate(zip(Q, N, T)):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([t, np.cross(n, t), n], 1), p
        q.append(b[mats[(i // max(run, 1)) % len(mats)]].xf(m))
    g = o.weights(join(q), smooth=0)
    o.layer(g, label, None, False, grow=False)
    return g


def bead_strings(o, drops=(2, 3.5, 5), r=.32, mats=BEADS, run=9, wide=1.0, seed=0, label="beads"):
    """strings of glass trade beads round the neck; run: so many beads of one colour in turn; drops: cm each string hangs down"""
    for k, d in enumerate(drops):
        beads(o, neck_line(o, d, wide * (1 + .02 * k)), r, tuple(mats[(k + j) % len(mats)] for j in range(len(mats))), run, label=label)


def bead_belt(o, z=7.5, rows=3, r=.35, mats=BEADS, run=7, tilt=0.0):
    a = np.linspace(-180, 180, 48, endpoint=False)
    for k in range(rows):
        h = Z(z) - k * r * 2.1 * CM - np.cos(np.radians(a)) * tilt * CM * .5
        beads(o, o.spot(a, h)[0], r, tuple(mats[(k + j) % len(mats)] for j in range(len(mats))), run)


def anklets(o, mt="copper", n=(7, 7), legs=(.86, .965), arms=(.84, .95), r=.38, spiral=False, upper=0, seed=0):
    """copper, brass or iron rings on shins and forearms, as in Katanga; n = (each leg, each arm); upper: rings above the elbow"""
    for s in ("L", "R"):
        if n[0]:
            rings(o, s + "Leg", legs, n[0], r, mt, spiral, seed=seed)
        if n[1]:
            rings(o, s + "Arm", arms, n[1], r * .9, mt, spiral, seed=seed + 1)
        if upper:
            rings(o, s + "Arm", (.36, .36 + .016 * upper), upper, r, mt, spiral, seed=seed + 2)


def satchel(o, side=-1, z=6.7, angle=None, mt="leather #6b4526 wear=.5", w=16, h=17, strap=2.4, over=.95, fringe_=0, **kw):
    """bag on a strap over the other shoulder; side -1: hangs on the right hip"""
    a = angle if angle is not None else 82 * side
    o.sling(-side, a, Z(z) + h * .4 * CM, strap, stuff(mt), over=over, label="bag")
    return o.put(bag(w, h, 5, stuff(mt), fringe_=fringe_, **kw).scale(CM), a, Z(z) + h * .5 * CM, label="bag", upright=.9)


def quiver(o, kind="hausa_quiver", angle=168, z=8.6, turn=-16, strap="leather #5a3a22 wear=.6", side=1):
    """quiver full of arrows on the back, on a strap. kind: hausa_quiver (cut leather) or lunda_quiver (hide), or another quiver of blade.py"""
    from . import blade
    if strap:
        o.sling(side, -80, 7.4, 2.0, strap)
    return o.put(blade.make(kind), angle, z, turn=turn, upright=1.0, label="quiver")


def kapok_charges(o, z="waist", mt="hide #3a281c", n=7):
    """hunter's cartridge pouch of Central Africa: a broad curved pocket of hide in front of the belly on a strap"""
    p, P, N = o.belt(z, 3, stuff(mt), label="belt")
    k = np.linspace(-34, 34, 24)
    u = np.linspace(0, 1, 9)
    A, U = np.meshgrid(k, u)
    X, M = o.spot(A, Z(z) + .25 - U * .95 * (1 - (np.abs(A) / 40) ** 4 * .5))
    V = X + unit(M * (1, 1, .2)) * ((.6 + 2.6 * np.sin(np.pi * np.clip(U * .9 + .08, 0, 1)) ** .7 * (1 - (np.abs(A) / 34.5) ** 6)) * CM)[..., None]
    g = grid(V, mat=stuff(mt))
    g = g if (g.normals() * M.reshape(-1, 3)).sum() > 0 else g.flip()
    o.layer(o.weights(thicken(g, .4 * CM, 0), smooth=3), "pouch", None, False, grow=False)
    return P, N


# ================================================================ ZULU
def umutsha(o, front="tails", back="cow", length=(30, 40), width=(0, 42), hem=4.5, z=7.35, belt="hide #6b4a30", tails_=(GENET, MONKEY), n=11, spread_=36, sides=0, beads_=None, seed=0, under=True, fur_=1.2, **kw):
    """Zulu loin dress. back: ibheshu, a flap of calf skin (material) to height hem; front: isinene, "tails" twisted from strips of genet and monkey, or a material for a flap of skin; sides > 0: tails all round (insimba kilt, that many); beads_: material list for a bead string"""
    zz = Z(z)
    line = waist_line(o, zz)
    items = [dict(at=180, width=width[1], hem=hem, mat=back, corner=7, rag=.8)]
    if front != "tails":
        items.append(dict(at=0, width=width[0] or 22, hem=zz - length[0] * CM, mat=front, corner=3, rag=.8))
    elif under:
        items.append(dict(at=0, width=17, hem=zz - 19 * CM, mat="hide #5a3f2a", corner=3, rag=.4))
    c = flaps(o, items, zz, ease=.5, belt=None, fur_=fur_, seed=seed, label="ibheshu", **kw)
    if sides:
        a = np.linspace(-180, 180, sides, endpoint=False)
        tails(o, a, zz, length[1] * .9, 1.15, [t[0] for t in tails_], [t[1] for t in tails_], 34, 3.2, seed + 3)
    if front == "tails":
        for k in range(2):
            a = np.linspace(-spread_, spread_, n - k)
            tails(o, a, zz - k * .02, length[0] * (1 - .06 * k), 1.25, [t[0] for t in tails_[k:] + tails_[:k]], [t[1] for t in tails_[k:] + tails_[:k]], 48, 3.2, seed + k, out=.4 + .5 * k)
    for k in range(2):
        waist_cord(o, line, .5, belt, .7 - 1.25 * k)
    if beads_:
        beads(o, line[0] + (0, 0, 2.0 * CM), .38, BEADS if beads_ is True else tuple(beads_), 8)
    return c


def kaross(o, mt="leopard", side=70, hem="seat", front=34, fur_=1.6, paws=18, tie=True, seed=0, label="kaross", flare=6, lining="suede #a98a62", **kw):
    """cape of leopard, genet, jackal or antelope skins with the hair on, over both shoulders; paws: cm the legs hang down"""
    zb = Z(hem)
    zl = zb - paws * CM
    T = (-128, -88, 88, 128, 180)

    def edge(P):
        a = np.degrees(np.arctan2(P[:, 1], P[:, 0] - .05))
        y = np.radians(np.min([np.abs((a - t + 180) % 360 - 180) for t in T], 0)) * 1.7
        return np.minimum(zb + 1.6 * CM * wob(np.radians(a) * 4, seed) - P[:, 2], np.maximum(y - 2.6 * CM * (1 + .3 * wob(P[:, 2] * 5, seed + 1)), zl - P[:, 2]))
    with behaves(o, "suede"):
        c = o.cape(label, stuff(mt), h=GRID, hem=zl, side=side, front=front, ease=2.0, flare=flare, full=(1.03, 1.12), cuts=dict(hem=edge), thick=.45, **kw)
    if lining:
        lined(o, c, lining)
    if fur_:
        for e in ("hem", "front"):
            edge_fur(o, c, e, fur_, "strand " + hair_of(mt), seed=seed)
    if tie:
        o.cord([(.85, .75, 10.35), (1.05, 0, 10.1), (.85, -.75, 10.35)], .4, "hide #5a3f2a", label="cords")
    return c


def blanket(o, mt="wool #7a4a2c", shoulder=1, hem="knee", border=("wool #1d1a1c", 6, 10), seed=0, label="blanket", **kw):
    """trade blanket worn like a cloak over one shoulder: older men, scouts, Basotho and Usuthu riders"""
    return toga(o, mt, shoulder, hem, 1.0, 4, 8, back=36, border=border, seed=seed, label=label, **kw)


def bravery_beads(o, drop=26, side=0, mt="wood #7a4f2c wear=.6", n=None, r=.85):
    """iziqu: interlocking willow blocks on a string, from the neck or over one shoulder (side 1, -1): given for bravery"""
    P = neck_line(o, drop) if not side else over_shoulder(o, side, -78, 7.6)
    return o.beads(P, r, mt, .80, squash=(.62, 1.25, .9), label="beads", shape=o.core)


def snuff(o, drop=9, z=None, angle=-60, spoon=True, seed=0):
    """snuff gourd on a neck string (and a bone spoon at the belt)"""
    neck_charms(o, drop, [gourd(5.2, "lacquer #7a4a22 rough=.4 coat=.3", .4)], r=.16, mt="leather #2a1a12")
    if spoon:
        q = tube([(.3, 0, 0), (.35, 0, -6), (.4, 0, -9)], [.22, .2, .24], 6, "bone") + ball(1.0, "bone", 10, (.3, 1, 1.5)).move(.45, 0, -10.2)
        hang_on(o, [q], *(np.asarray(x).reshape(-1, 3) for x in o.spot([angle], [z or 7.3])), at=[0], label="spoon")


def sleeping_mat(o, L=62, r=6.5, mt="straw #b89a5e", z=9.2, tilt=12, angle=180, tie="rope"):
    """rolled grass mat carried on the back by the udibi boys"""
    n = 40
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + .02 * np.cos(a * 20)
    y = np.linspace(-L / 2, L / 2, 40)
    V = np.stack([np.repeat(((r * k) * np.cos(a) + r)[None], 40, 0) * (1 + .015 * np.sin(y * 3))[:, None], np.repeat(y[:, None], n, 1), np.repeat((r * k * np.sin(a))[None], 40, 0)], -1)
    p = grid(V, wrap=True, mat=mt, caps=True)
    p = p if (p.normals()[:1600] * (p.v[:1600] - (r, 0, 0)) * (1, 0, 1)).sum() > 0 else p.flip()
    for e in (-1, 1):                                           # the rolled ends
        s = np.linspace(0, 4.2 * 2 * np.pi, 90)
        p = p + tube(np.stack([r + (r * .95 * (1 - s / s[-1] * .9)) * np.cos(s), 0 * s + e * (L / 2 + .05), (r * .95 * (1 - s / s[-1] * .9)) * np.sin(s)], 1), .35, 5, mt)
    for y0 in (-L * .28, L * .28):
        p = p + tube(np.stack([r + (r + .35) * np.cos(a), 0 * a + y0, (r + .35) * np.sin(a)], 1), .4, 6, tie, closed=True) + tube(np.stack([r + (r + .35) * np.cos(a), 0 * a + y0 + 1.1, (r + .35) * np.sin(a)], 1), .4, 6, tie, closed=True)
    return o.put(p.scale(CM).rot("x", tilt), angle, z, label="mat", upright=1.0)


# ================================================================ whole men
SETS = {}


def dress(names_, body="average", tone="ashanti", hint=""):
    """decorator: fn(o, seed, ragged, **options) dresses a man; hint = what others make for him"""
    def put(fn):
        for n in names_.split("|"):
            SETS[n.strip()] = dict(fn=fn, body=body, tone=tone, hint=hint, name=names_.split("|")[0].strip())
        return fn
    return put


def names():
    return sorted(SETS)


def find(name):
    n = name.lower().strip()
    if n in SETS:
        return SETS[n]
    k = [x for x in SETS if n in x or x in n]
    if not k:
        raise KeyError("no set '%s'; known: %s" % (name, ", ".join(names())))
    return SETS[k[0]]


def wear(o, name, tone=None, **kw):
    """dresses o as one of names(); returns {name: Cloth} for more trims. Common options: seed, ragged 0..1, and the colours of the set"""
    s = find(name)
    if "o" not in o.__dict__:                                   # a Soldier has the skin of its face already
        skin(o, tone or s["tone"])
    return s["fn"](o, **kw) or {}


def dressed(name, f=None, body=None, rig="Musketman_ArmorA", tone=None, label=None, ready=True, **kw):
    """a plain Figure in this dress (without head, hands, hat and weapon) -> figure, outfit, cloths, colour of the skin"""
    from .figure import Figure
    from .skin import Body
    from .garment import Outfit
    s = find(name)
    f = f or Figure(label or name, rig)
    o = Outfit(Body(body or s["body"]))
    c = wear(o, name, tone, **kw)
    if ready:
        o.dress(f)
    return f, o, c, TONES.get(tone or s["tone"], tone or s["tone"])


# the first name of a set: way of fighting, people, options of Soldier, hat, shoes, weapons (shields go on the left arm by themselves)
H, A, E, L, U = "hausa-fulani", "akan", "ethiopian-oromo", "lunda-kongo", "zulu"
RED_BOOT, SANDAL, BARE = ("riding boot", "#7a2a1c"), ("leather sandal", "#5a3520"), ("bare", dict(dirt=.5))
VEIL, WHITE_WRAP = ("hausa", dict(color="#1d2a4d")), ("hausa", dict(color="#e8e2d3", down=True))
LOOKS = {
    "fulani herdsman": ("staff", H, dict(variant=7, age=24, hair="cornrows", beard="none"), "malafa", SANDAL, ["staff"]),
    "hausa gunner": ("musket", H, dict(variant=1, age=34, beard="short"), ("hausa", dict(color="#1d2a4d", down=True)), SANDAL, ["dane gun"]),
    "flag bearer": ("spear_shield", H, dict(variant=1, age=35, beard="short"), WHITE_WRAP, SANDAL, ["hausa_spear", "sokoto_shield"]),
    "yan baka bowman": ("bow", H, dict(variant=6, age=40, beard="short"), "dozo", BARE, ["hausa_bow"]),
    "rifles of the caliph": ("rifle", H, dict(variant=3, age=30), "fez", SANDAL, ["snider"]),
    "fulani horseman": ("lancer", H, dict(variant=5, age=32), VEIL, RED_BOOT, ["hausa_spear"]),
    "lifida knight": ("lancer", H, dict(variant=4, age=37), "lifida", RED_BOOT, ["lifida_lance"]),
    "dogarai": ("sword", H, dict(variant=2, age=38, beard="short"), "dogarai", RED_BOOT, ["takouba"]),
    "hisba watch": ("staff", H, dict(variant=8, age=36, beard="short"), "kofia", SANDAL, ["staff"]),
    "sokoto gunner": ("crew_left", H, dict(variant=9, age=28), "topi", BARE, []),
    "akwansrafo": ("sword", A, dict(variant=5, age=34), "akan_cap", BARE, ["machete"]),
    "asafo musketeer": ("musket", A, dict(variant=1, age=36), "asafo", BARE, ["dane gun"]),
    "afena swordbearer": ("sword", A, dict(variant=3, age=30), "swordbearer", SANDAL, ["afena"]),
    "town asafo": ("musket", A, dict(variant=4, age=27, hair="short"), None, BARE, ["trade gun"]),
    "hausa force": ("line", H, dict(variant=3, age=30), "fez", BARE, [("snider", dict(bayonet=True))]),
    "dagomba horseman": ("lancer", H, dict(variant=0, age=33), ("fez_soft", dict(color="#8c2420")), RED_BOOT, ["hausa_spear"]),
    "mamprusi knight": ("lancer", A, dict(variant=8, age=39, beard="short"), WHITE_WRAP, RED_BOOT, ["lifida_lance"]),
    "kwadwom forest scout": ("bow", A, dict(variant=6, age=42), "kwadwom", BARE, ["asante_bow"]),
    "yaa asantewaa's fighter": ("musket", A, dict(variant=2, age=30, female=True), None, BARE, ["dane gun"]),
    "ashanti elder": ("sword", A, dict(variant=7, age=60, beard="full"), "ashanti", SANDAL, ["afena"]),
    "shifta": ("rifle", E, dict(variant=5, age=28, hair="gofere"), None, SANDAL, ["gras"]),
    "tewodros musketeer": ("musket", E, dict(variant=3, age=35, beard="short", hair="cornrow tails"), None, BARE, ["matchlock musket"]),
    "gondar spearman": ("spear_shield", E, dict(variant=1, age=36, beard="full"), "lion_mane", BARE, ["ethiopian", "gasha"]),
    "chewa levy": ("spear_shield", E, dict(variant=6, age=30, beard="short"), None, BARE, ["ethiopian", "gasha_plain"]),
    "adwa rifleman": ("rifle", E, dict(variant=2, age=33, beard="short"), "ethiopian_wrap", BARE, ["remington rolling block"]),
    "oromo horseman": ("lancer", E, dict(variant=4, age=28), "oromo", BARE, ["ethiopian"]),
    "yejju horseman": ("lancer", E, dict(variant=7, age=40, beard="full"), "ethiopian_horn", BARE, ["ethiopian"]),
    "bajirond sharpshooter": ("rifle", E, dict(variant=4, age=45, beard="full"), "ethiopian_wrap", BARE, ["gras"]),
    "kitet levy": ("spear", E, dict(variant=8, age=42, beard="short"), None, BARE, ["ethiopian"]),
    "kebur zabagna": ("rifle", E, dict(variant=9, age=27), "zabagna", BARE, ["vz 24"]),
    "arbegnoch": ("rifle", E, dict(variant=6, age=30, beard="full", hair="gofere"), None, BARE, ["carcano"]),
    "ethiopian gunner": ("crew_left", E, dict(variant=3, age=32), "ethiopian_wrap", BARE, []),
    "pombeiro": ("staff", L, dict(variant=3, age=34), "straw_cloth", BARE, ["staff"]),
    "lazarina gunner": ("musket", L, dict(variant=4, age=29), "kongo_feathers", BARE, ["lazarina"]),
    "mwata yamvo swordsman": ("sword_shield", L, dict(variant=1, age=35), "lunda", BARE, ["lunda", "lunda_shield"]),
    "village levy": ("bow", L, dict(variant=7, age=26, hair="short"), None, BARE, ["lunda_bow"]),
    "garenganze rifle": ("musket", L, dict(variant=8, age=38, beard="short"), "straw_cloth", BARE, ["trade gun"]),
    "ox rider": ("lancer", L, dict(variant=9, age=27), "ovimbundu", BARE, ["lunda_spear"]),
    "litter guard": ("spear_shield", L, dict(variant=5, age=30), "kongo_feathers", BARE, ["lunda_spear", "lunda_shield"]),
    "chokwe hunter": ("musket", L, dict(variant=2, age=38, beard="short"), "chokwe", BARE, ["lazarina"]),
    "chiwaya band": ("musket", L, dict(variant=6, age=31, hair="short"), None, BARE, ["lazarina"]),
    "baluba youth": ("sword", L, dict(variant=0, age=18, hair="short"), None, BARE, ["machete"]),
    "trade gunner": ("crew_left", L, dict(variant=4, age=33), None, BARE, []),
    "udibi runner": ("staff", U, dict(variant=5, age=13), None, BARE, ["knobkerrie"]),
    "john dunn's gunman": ("musket", U, dict(variant=3, age=45, beard="full"), "zulu_ring", BARE, ["trade gun"]),
    "impi": ("spear_shield", U, dict(variant=1, age=28), "zulu", BARE, ["iklwa", "zulu_shield"]),
    "ingobamakhosi": ("rifle", U, dict(variant=2, age=22), "zulu", BARE, ["martini henry"]),
    "homestead guard": ("club_shield", U, dict(variant=4, age=62, beard="full"), "zulu_ring", BARE, ["knobkerrie", "zulu_shield_small"]),
    "usuthu horseman": ("rider", U, dict(variant=6, age=34), ("slouch hat", dict(color="brown", trim="red")), BARE, ["martini henry"]),
    "zulu royal horse": ("lancer", U, dict(variant=7, age=36), "zulu_chief", BARE, ["isijula"]),
    "isigijimi": ("hunter", U, dict(variant=8, age=25), None, BARE, ["martini henry"]),
    "bambatha rebel": ("spear_shield", U, dict(variant=9, age=30), "zulu_rebel", BARE, ["isijula", "zulu_shield_small"]),
    "stick fighter": ("club_shield", U, dict(variant=0, age=35, beard="short"), "zulu_rebel", BARE, ["knobkerrie", "zulu_shield_small"]),
    "zulu gunner": ("crew_left", U, dict(variant=2, age=30), "zulu_ring", BARE, []),
}


def _put(fn, what, **more):
    """hat, shoes or weapon given as "name", ("name", "colour") or ("name", dict(...))"""
    a = what if isinstance(what, tuple) else (what,)
    fn(*[x for x in a if not isinstance(x, dict)], **{**{k: v for x in a if isinstance(x, dict) for k, v in x.items()}, **more})


def man(name, label=None, weapon=True, hat=True, shoes=True, dress=None, **person):
    """a whole Soldier by name: person, dress, hat, shoes, weapons as in LOOKS; add more to it, then .done("dry"). hat, shoes: None = none, or "name" or ("name", dict(color=...)); weapon: None or a list of them;
    dress: options of the set (seed, ragged, colours); person: options of Soldier (fights, who, build, variant, age, beard, hair, at ...). s.worn = {name: Cloth}"""
    from .soldier import Soldier
    q = find(name)
    fights, who, p, h, sh, arms = LOOKS[q["name"]]
    p = {"build": q["body"], **p, **person}
    s = Soldier(label or name.title(), p.pop("fights", fights), p.pop("who", who), **p)
    s.worn = wear(s, name, **(dress or {}))
    h, sh, arms = (d if x is True else x for d, x in ((h, hat), (sh, shoes), (arms, weapon)))
    if h:
        _put(s.hat, h)
    _put(s.shoes, sh or BARE)
    for x in arms or ():
        _put(s.weapon, x)
    return s


# ---- Sokoto
@dress("fulani herdsman", "lean", "fulani", "headgear: conical Fulani hat of straw and leather; staff over the shoulders; leather sandals; hair in plaits")
def s_fulani(o, mt="fugu white", apron_="leather #6f4a2a", seed=0, ragged=.15, **kw):
    c = fulani_tunic(o, mt, apron_=apron_, seed=seed, ragged=ragged, **kw)
    neck_charms(o, 9, n=3, seed=seed)
    satchel(o, -1, 6.6, w=14, h=13, mt="leather #7a4a2a wear=.6", fringe_=7)
    rings(o, "LArm", (.88, .93), 2, .3, "brass")
    return dict(tunic=c)


@dress("hausa gunner | hausa musketeer", "average", "hausa", "indigo turban with a veil below the chin; long flintlock; sandals")
def s_gunner(o, mt=INDIGO, trousers="cotton #cfc4a4", seed=0, ragged=.1, stitching="#8fa2b8", **kw):
    t = wando(o, trousers, "needle #cfc4a4 ink=#2c4a78")
    c = tobe(o, mt, 3.0, stitching, seed=seed, belt="cotton #8f2a22", **kw)
    baldric(o, 1, mt="leather #5a2c1a wear=.6", width=3.5, tassels=0, charms=4, seed=seed)
    satchel(o, -1, 6.7, w=12, h=13, mt="leather #7a2f1c wear=.6", strap=1.8, fringe_=6)
    return dict(trousers=t, robe=c)


@dress("flag bearer | sokoto spearman | jihad flag bearer", "average", "hausa", "white turban; spears, hide shield, flag; sandals")
def s_flag(o, mt=WHITE, trousers=WHITE, stitching="#c9b98a", seed=0, ragged=0, sleeves="folded", **kw):
    t = wando(o, trousers, "needle #e6dfcf ink=#4a6a4a")
    u = o.tight("shirt", "cotton #7f93ad", "arm", (0, .92), thick=.3, sag=.25)
    c = riga(o, mt, stitching, sleeves, seed=seed, ragged=ragged, **kw)
    baldric(o, 1, ("wool #8f211c", "wool #2f6a3c", "wool #8f211c"), tassels=2)
    return dict(trousers=t, robe=c)


@dress("yan baka bowman | hunter of kano | dozo", "wiry", "hausa", "leather cap or hunter's cap with charms; bow, quiver; barefoot or sandals")
def s_baka(o, mt="cotton #7a5230 dirt=.6 wear=.4", trousers="cotton #8a6a42 dirt=.6", skin_="genet", seed=0, ragged=.45, charms=9.5, arrows=True, **kw):
    t = o.legs("trousers", stuff(trousers), h=GRID, length=.60, ease={0: 4, .3: 6, .6: 5}, crotch=7, full=(1.12, 1.2))
    flaps(o, [dict(at=200, width=34, hem=5.0, mat=skin_, paws=12, tail=24)], 7.6, belt="leather #4a2a18")
    c = smock(o, mt, "crotch", None, .36, (3, 4, 6), 12, (5, 7, 8), (1.07, 1.12, 1.25), seed=seed, ragged=ragged, **kw)
    amulets(o, c, charms, lambda P: 10.0 - P[:, 2], mats=("leather #5a2f1c wear=.6", "leather #33201a wear=.5", "leather #7a4a26 wear=.6"), silver=0, sleeves=False, seed=seed)
    neck_charms(o, 15, kinds=["horn", "packet", "claw", "packet", "horn"], n=5, seed=seed)
    satchel(o, -1, 6.5, mt="hide #6a4a2c", w=15, h=17, fringe_=10)
    quiver(o) if arrows else None
    return dict(trousers=t, smock=c)


@dress("rifles of the caliph | caliph rifleman", "average", "hausa", "red fez; Snider or Martini rifle; sandals")
def s_caliph(o, mt="cotton #ddd4bf", trousers="cotton #ddd4bf", seed=0, ragged=.1, **kw):
    t = wando(o, trousers, "needle #ddd4bf ink=#8c2420")
    c = tobe(o, mt, "knee", "#8c2420", ease=(4, 5, 7), flare=12, belt="cotton #8c2420", seed=seed, **kw)
    cartridge_belt(o, "waist", style="pouches", n=30)
    bandolier(o, 1, 24)
    return dict(trousers=t, robe=c)


@dress("fulani horseman | sokoto horseman | emir's horseman", "average", "fulani", "turban with veil; spear, sword; leather riding boots; rider")
def s_horse(o, mt="indigo", stitching="#c9bd98", cloak=None, trousers=WHITE, seed=0, ragged=0, **kw):
    t = wando(o, trousers, "needle #e6dfcf ink=#2c4a78", seat=4, crotch=2)
    if cloak:
        c = kaftan(o, mt, "calf", stitching, ride=True, seed=seed, **kw)
        burnous(o, cloak, trim="cotton #8c2420", seed=seed)
    else:
        c = riga(o, mt, stitching, "folded", 2.2, ride=True, seed=seed, **kw)
    baldric(o, 1, ("wool #8f211c", "wool #c8962e"), tassels=2)
    return dict(trousers=t, robe=c)


@dress("lifida knight", "strong", "hausa", "quilted or brass helmet with plumes; lance; rider, horse in the same quilts")
def s_lifida(o, mt="lifida lozenge", trousers="lifida checks", seed=0, ragged=0, **kw):
    t = o.legs("trousers", stuff(trousers), h=GRID, fabric="quilt", length=.94, ease={0: 4, .3: 5, .6: 4, 1: 3}, full=(1.03, 1.05), thick=.9)
    c = lifida(o, mt, **kw)
    baldric(o, 1, ("wool #2f6a3c", "wool #c8962e"), tassels=2)
    return dict(trousers=t, coat=c)


@dress("dogarai | emir's bodyguard", "strong", "hausa", "red turban with a green tail, high and full; sword, staff or old rifle; red leather boots or sandals")
def s_dogarai(o, mt="cotton #9a231d", second="cotton #2f6b3a", trousers="cotton #9a231d", seed=0, ragged=0, ride=False, sleeves="half", **kw):
    t = wando(o, trousers, "needle #9a231d ink=#e0c060", **(dict(seat=4, crotch=2) if ride else {}))
    u = o.tight("shirt", stuff("cotton #2f6b3a"), "arm", (0, .94), thick=.3, sag=.25)
    c = riga(o, mt, "#e0c060", sleeves, 2.3, panels=(second, 26), ride=ride, seed=seed, **kw)
    baldric(o, 1, ("wool #c8962e", "wool #2f6b3a", "wool #c8962e"), tassels=2, charms=3)
    return dict(trousers=t, robe=c)


@dress("hisba watch | hausa townsman", "average", "hausa", "white cap or small turban; staff, sword; sandals")
def s_hisba(o, mt="cotton #d9cfb8", trousers="cotton #cfc4a4", stitching="#4a7a5a", sash="cotton #2f6a3c", seed=0, ragged=0, **kw):
    t = wando(o, trousers, None)
    c = kaftan(o, mt, 2.9, stitching, seed=seed, ragged=ragged, cinch=("waist",), **kw)
    o.sash("waist", 9, stuff(sash), folds=5, seed=seed)
    baldric(o, 1, mt="leather #5a2c1a wear=.6", width=3.5, tassels=1)
    return dict(trousers=t, robe=c)


@dress("sokoto gunner | zaria gunner", "strong", "hausa", "small turban; bare arms; crew of a gun")
def s_zaria(o, trousers="cotton #b9ab88 dirt=.6", sash="indigo", seed=0, ragged=.3, **kw):
    t = wando(o, trousers, None, seat=8)
    c = fulani_tunic(o, "fugu brown", "seat", seed=seed, ragged=ragged) if seed % 2 else None
    o.sash("waist", 12, stuff(sash), folds=6, seed=seed)
    o.hang(60, 7.9, 34, 8, stuff(sash), fringe=3)
    neck_charms(o, 12, n=4, seed=seed)
    return dict(trousers=t, tunic=c)


# ---- Ashanti
@dress("akwansrafo | path guard", "wiry", "ashanti", "leopard or hide cap; cutlass, trade gun; barefoot")
def s_akwan(o, mt="cotton #6d3a24 dirt=.5", seed=0, ragged=.25, **kw):
    c = wrap(o, mt, 4.6, end=20, seed=seed, ragged=ragged, **kw)
    ntoa(o, n=7, metal="brass", box="wood #5a3a22 wear=.5")
    neck_charms(o, 18, n=6, seed=seed)
    neck_charms(o, 8, kinds=["cowrie", "claw"], n=5, seed=seed + 1)
    satchel(o, 1, 6.6, mt="hide #5a4028", w=13, h=14, fringe_=6)
    rings(o, "LArm", (.36, .38), 2, .5, "leather #5a2f1c")
    rings(o, "RLeg", (.55, .56), 1, .5, "leather #5a2f1c")
    return dict(cloth=c)


@dress("asafo musketeer | ashanti captain", "strong", "ashanti", "ram-horn cap with gold, feathers; long Dane gun; barefoot or red leather boots")
def s_asafo(o, mt="cotton #7d5a34 dirt=.7 wear=.4", cloth_="cotton #6d2f22 dirt=.4", gap=6.2, silver=.12, metal="silver", seed=0, ragged=.2, **kw):
    w = wrap(o, cloth_, 4.7, roll=0, end=0, seed=seed, ragged=ragged)
    c = batakari(o, mt, gap=gap, silver=silver, metal=metal, seed=seed, **kw)
    ntoa(o, 7.85, n=8, seed=seed)
    neck_charms(o, 13, kinds=["horn", "packet", "disc", "packet", "horn"], n=5, seed=seed, metal="gold", silver=0)
    for s in ("LLeg", "RLeg"):
        rings(o, s, (.55, .565), 2, .45, "leather #5a2f1c")
    return dict(cloth=w, smock=c)


@dress("afena swordbearer | ashanti swordbearer", "strong", "ashanti", "cap with eagle feathers and gold; gold-hilted curved sword; barefoot or sandals")
def s_afena(o, mt="kente gold", hem=2.6, seed=0, ragged=0, **kw):
    c = wrap(o, mt, hem, 8.15, 1.5, 7, (1.06, 1.3), 38, 20, 6, seed=seed, **kw)
    gold(o, "disc beads arms legs", seed=seed)
    ntoa(o, 7.9, n=6, charms=0)
    return dict(cloth=c)


@dress("town asafo | fante asafo company | ashanti gunner", "average", "ashanti", "bare head or cap; trade gun, cutlass, company flag; barefoot")
def s_town(o, mt="trade #8c2a24 c2=#e6dcc6 c3=#22345a style=stripe", second=None, seed=0, ragged=.15, top_=None, **kw):
    c = wrap(o, mt, 4.2, end=26, seed=seed, ragged=ragged, **kw)
    if top_:
        shirt(o, top_, sleeve=.30, seed=seed, ragged=ragged)
    ntoa(o, n=8, metal="brass", seed=seed)
    neck_charms(o, 14, n=4, kinds=["claw", "packet", "claw", "claw"], seed=seed)
    if second:
        shoulder_folds(o, second, 1, back=40, seed=seed)
    rings(o, "LArm", (.9, .94), 2, .4, "brass")
    return dict(cloth=c)


@dress("hausa force | gold coast constabulary", "average", "hausa", "red fez with tassel; Snider or Martini rifle; barefoot, or gaiters")
def s_force(o, blue="wool #22305a", seed=0, ragged=0, belt="leather #2a1a12", **kw):
    c, t = zouave(o, blue, blue, **kw)
    cartridge_belt(o, 7.75, style="pouches", n=20, mt=belt, width=5)
    o.sling(1, -80, 7.0, 4, belt)
    return dict(jacket=c, trousers=t)


@dress("dagomba horseman | mossi horseman", "average", "ashanti", "red cap or turban; spear; long boots of red leather with patterns; rider")
def s_dagomba(o, mt="fugu blue", trousers="fugu white", hem=4.6, seed=0, ragged=0, charms=0, **kw):
    t = wando(o, trousers, None, seat=4, crotch=2)
    c = smock(o, mt, hem, ride=True, flare=26, seed=seed, **kw)
    if charms:
        amulets(o, c, charms, lambda P: 10.0 - P[:, 2], seed=seed, silver=.2)
    baldric(o, 1, mt="leather #7a2a1c wear=.6", width=4, tassels=2, charms=3)
    neck_charms(o, 12, n=4, seed=seed)
    return dict(trousers=t, smock=c)


@dress("mamprusi knight", "strong", "ashanti", "turban; lance; red leather boots; rider on a decorated horse")
def s_mamprusi(o, mt="lifida #2f4a7a c2=#d9ceb4 c3=#8c2a24 style=checks", trousers="fugu white", seed=0, ragged=0, **kw):
    t = wando(o, trousers, None, seat=4, crotch=2)
    c = lifida(o, mt, 3.4, .55, 5, trim="cotton #d9ceb4", **kw)
    baldric(o, 1, mt="leather #7a2a1c wear=.6", width=4, tassels=2, charms=3)
    neck_charms(o, 12, n=5, seed=seed, silver=.4)
    return dict(trousers=t, coat=c)


@dress("kwadwom forest scout | kwadwumfo", "wiry", "ashanti", "huge head-dress of ram horns, gold and eagle feathers; bow, knives; barefoot or red boots")
def s_kwadwom(o, mt="cotton #8a2f22 dirt=.4", cloth_="cotton #6a4a2a dirt=.5", gap=5.4, seed=0, ragged=.1, arrows=True, **kw):
    w = wrap(o, cloth_, 5.0, roll=0, end=0, seed=seed, ragged=ragged)
    c = batakari(o, mt, "hip", gap, .3, "gold", sleeve=.22, mix=dict(packet=7, tube=3, horn=1, cowrie=2), seed=seed, **kw)
    ntoa(o, 7.75, n=7, seed=seed)
    a = [-56, -40, -24, 24, 40, 56]
    tails(o, a, 7.6, 34, 1.7, ["strand #e0d6c0", "strand #6f4a2c"], None, 60, 8, seed)
    neck_charms(o, 15, kinds=["horn", "claw", "horn", "claw", "horn"], n=7, seed=seed)
    rings(o, "LArm", (.86, .94), 3, .5, "gold")
    quiver(o) if arrows else None
    return dict(cloth=w, smock=c)


@dress("yaa asantewaa's fighter | ashanti woman", "woman", "ashanti", "head cloth or bare; Dane gun, cutlass; barefoot")
def s_yaa(o, mt="adinkra #2a201c ink=#8a4a2c", smock_=None, seed=0, ragged=.1, cloth2="kente blue", **kw):
    c = bodice(o, mt, (9.4, 4.4), **kw)
    s = batakari(o, smock_, gap=8, seed=seed) if smock_ else None
    if cloth2:
        o.sash("waist", 10, stuff(cloth2), folds=5, seed=seed)
        o.hang(-24, 7.9, 24, 7, stuff(cloth2), folds=3, fringe=2.5)
    ntoa(o, 7.7, n=7, metal="brass", seed=seed)
    bead_strings(o, (1.5, 4), .4, mats=("gold", "coral #7a2a1c", "pearl #e8dcc0"), run=5)
    neck_charms(o, 12, n=3, seed=seed)
    rings(o, "LArm", (.88, .93), 2, .4, "brass")
    return dict(cloth=c, smock=s)


@dress("ashanti elder | ashanti chief", "heavy", "ashanti", "gold-studded headband; state sword; black sandals")
def s_chief(o, mt="kente gold", seed=0, ragged=0, **kw):
    c = toga(o, mt, seed=seed, **kw)
    gold(o, "disc arms legs", drop=19, seed=seed)
    return dict(cloth=c)


# ---- Ethiopia
@dress("shifta | afar man", "lean", "ethiopia", "long butter-dressed hair (gofere); rifle, curved knife; sandals")
def s_shifta(o, style="crossed", mt="cotton #ddd3bb dirt=.4", border=None, seed=0, ragged=.35, **kw):
    c = shamma(o, style, mt, border, hem=4.0, seed=seed, ragged=ragged, **kw)
    cartridge_belt(o, 7.9, 30)
    neck_charms(o, 7, n=2, seed=seed, r=.18)
    return dict(cloth=c)


@dress("tewodros musketeer | ethiopian musketeer", "average", "ethiopia", "bare head or white head cloth; matchlock, shotel; barefoot")
def s_tewodros(o, style="toga", mt=SHAMMA, border="cotton #9c2420", seed=0, ragged=.1, **kw):
    t = suri(o, "cotton #ddd4c0", .62)
    s = qemis(o, "cotton #ddd4c0", "thigh")
    o.belt("waist", 6, "leather #5a2f1c wear=.6")
    c = shamma(o, style, mt, border, seed=seed, ragged=ragged, **kw)
    satchel(o, -1, 6.9, w=12, h=12, mt="leather #7a3a1f wear=.6", strap=2)
    return dict(trousers=t, shirt=s, cloth=c)


@dress("gondar spearman", "strong", "ethiopia", "lion-mane head band; round hide shield with silver, two spears, shotel; barefoot")
def s_gondar(o, cape_="lion", mt="cotton #ddd4c0", sash="cotton #9c2420", seed=0, ragged=0, **kw):
    t = suri(o, mt, .62)
    s = qemis(o, mt, "seat")
    o.sash("waist", 13, stuff(sash), folds=6, seed=seed)
    c = lembd(o, cape_, seed=seed, **kw)
    return dict(trousers=t, shirt=s, cape=c)


@dress("chewa levy | ethiopian levy", "lean", "ethiopia", "bare head, short hair; spear, round shield; barefoot")
def s_chewa(o, style="war", mt="cotton #d8cdb4 dirt=.5", border=None, seed=0, ragged=.35, shirt_=None, **kw):
    t = suri(o, "cotton #cfc4a8 dirt=.5", .60, 5, 7)
    s = qemis(o, shirt_, "seat", ragged=ragged) if shirt_ else None
    c = shamma(o, style, mt, border, seed=seed, **kw)
    return dict(trousers=t, shirt=s, cloth=c)


@dress("adwa rifleman", "average", "ethiopia", "white head cloth or bare head; Remington, Gras or Vetterli rifle, shotel; barefoot; flag green-yellow-red")
def s_adwa(o, style="war", mt=SHAMMA, border="cotton #9c2420", seed=0, ragged=.05, **kw):
    t = suri(o)
    s = qemis(o, SHAMMA, "thigh")
    cartridge_belt(o, 7.95, 34, "wide", "leather #7a2c1c wear=.5", 8)
    c = shamma(o, style, mt, border, seed=seed, **kw)
    return dict(trousers=t, shirt=s, cloth=c)


@dress("oromo horseman", "wiry", "oromo", "hair in long plaits or a mane band; spears, round shield; bare feet, big toe in the stirrup; rider")
def s_oromo(o, mt="cotton #d8cdb4 dirt=.4", border="cotton #7a2a22", seed=0, ragged=.1, **kw):
    t = suri(o, "cotton #cfc4a8", .55, 4, 2)
    c = shamma(o, "war", mt, border, seed=seed, **kw)
    neck_charms(o, 10, kinds=["claw", "packet", "claw"], n=3, seed=seed)
    rings(o, "LArm", (.86, .94), 4, .35, "brass")
    rings(o, "RArm", (.40, .42), 2, .5, "ivory")
    return dict(trousers=t, cloth=c)


@dress("yejju horseman | ethiopian noble", "strong", "ethiopia", "silver head band (akodama) with a mane; spear, silver shield; barefoot; rider")
def s_yejju(o, cape_="velvet", trim="silver", mt=None, seed=0, ragged=0, **kw):
    t = suri(o, seat=4, crotch=2)
    s = qemis(o, SHAMMA, "thigh", stitching="#2f5a7a")
    o.sash("waist", 12, "silk #8f2420", folds=6, seed=seed)
    c = lembd(o, cape_, mt, trim, seed=seed, **kw)
    return dict(trousers=t, shirt=s, cape=c)


@dress("bajirond sharpshooter", "average", "ethiopia", "white head cloth or felt hat; rifle; barefoot")
def s_bajirond(o, style="toga", mt=SHAMMA, border="cotton #9c2420", seed=0, ragged=0, **kw):
    t = suri(o)
    s = qemis(o, SHAMMA, "thigh")
    cartridge_belt(o, 7.95, 34)
    c = shamma(o, style, mt, border, seed=seed, **kw)
    bandolier(o, -1, 28)
    return dict(trousers=t, shirt=s, cloth=c)


@dress("kitet levy", "average", "ethiopia", "bare head, straw hat or cloth; any weapon: spear, sword, old rifle, club; barefoot")
def s_kitet(o, seed=0, ragged=.3, mt="cotton #d3c8ae dirt=.5", **kw):
    if seed % 3 == 0:
        t = suri(o, "cotton #c9bea2 dirt=.6", .98)
        return dict(trousers=t, shirt=qemis(o, "cotton #cfc4a8 dirt=.5", "seat", ragged=ragged, seed=seed), cloth=shamma(o, "toga", mt, None, 4.8, seed=seed, **kw))
    if seed % 3 == 1:
        t = suri(o, "cotton #b8a67e dirt=.6", .60)
        c = shamma(o, "shawl", mt, "cotton #7a2a22", 5.4, seed=seed, **kw)
        return dict(trousers=t, cloth=c)
    t = suri(o, "cotton #a8966c dirt=.6", .98)
    j = jacket(o, "cotton #8f8058 dirt=.5 wear=.5", ragged=ragged, seed=seed)
    o.belt("waist", 5, "leather #4a2c1a wear=.6")
    return dict(trousers=t, jacket=j)


@dress("kebur zabagna | imperial guard", "average", "ethiopia", "khaki sun helmet or cap with a lion-mane band; Mauser rifle; barefoot (men) or boots (officers)")
def s_guard(o, mt="cotton #a08a5a dirt=.25", officer=False, seed=0, ragged=0, puttees=True, **kw):
    t = suri(o, mt, .98, 4, 5)
    c = tunic(o, mt, "seat", (4.2, 0) if officer else (3.5, 5.5), epaulettes=True, seed=seed, **kw)
    if puttees and not officer:
        o.puttees("wool #8a7a52", (.56, .96), 9)
    cartridge_belt(o, "waist", style="pouches", n=30, mt="leather #6b4526 wear=.4", width=5)
    if officer:
        mane_shoulders(o, seed=seed)
        o.sling(-1, 82, 7.8, 3, "leather #6b4526 wear=.4")
    return dict(trousers=t, tunic=c)


@dress("arbegnoch | patriot of 1936", "lean", "ethiopia", "long wild hair; captured Italian rifle or Hotchkiss gun; barefoot or sandals")
def s_patriot(o, mt="cotton #978456 dirt=.6 wear=.5", cloth_="cotton #d8cdb4 dirt=.6", border="cotton #7a2a22", seed=0, ragged=.7, style="shoulder", **kw):
    t = suri(o, "cotton #8f7d52 dirt=.6 wear=.5", .98 if seed % 2 == 0 else .58, 4, 6)
    c = tunic(o, mt, "seat", ragged=ragged, seed=seed, buttons=5, **kw)
    cartridge_belt(o, "waist", 32)
    bandolier(o, 1, 26)
    w = shoulder_folds(o, cloth_, -1, back=48, front=8.0, seed=seed, border=(border, .2) if border else None) if style == "shoulder" else shamma(o, style, cloth_, border, seed=seed, ragged=ragged * .5) if style else None
    return dict(trousers=t, tunic=c, cloth=w)


@dress("ethiopian gunner", "average", "ethiopia", "white head cloth or bare head; crew of a gun; barefoot")
def s_ethgunner(o, seed=0, ragged=.1, mt="cotton #d8cdb4 dirt=.4", border="cotton #9c2420", **kw):
    t = suri(o, mt)
    s = qemis(o, mt, "seat", sleeve=.55, ragged=ragged, seed=seed)
    c = shamma(o, "war", SHAMMA, border, seed=seed, **kw)
    return dict(trousers=t, shirt=s, cloth=c)


# ---- Lunda, Chokwe, Luba, Kongo
@dress("pombeiro", "lean", "kongo", "straw hat; staff, gourd, trade goods; barefoot")
def s_pombeiro(o, mt="trade #23345a c2=#d9ceb4 c3=#8c2a24 style=check", shirt_="linen #cfc4a8 dirt=.5", vest="wool #5a3a2a wear=.6 dirt=.4", seed=0, ragged=.3, **kw):
    s = shirt(o, shirt_, "seat", .62, open_=9.6, seed=seed, ragged=ragged * .5)
    c = wrap(o, mt, 3.0, seed=seed, ragged=ragged, end=30, **kw)
    if vest:
        v = o.top("vest", stuff(vest), h=GRID, hem=7.8, ease=dict(chest=2.5, waist=3, hip=3), sleeve=None, front=[("neck", 5), ("chest", 6), (7.8, 9)], full=(1.03, 1, 1.03), neck=(8.5, 0))
        o.trim(v, "front", "wool #3a261c", .8, inset=0)
    satchel(o, -1, 6.6, fringe_=0)
    neck_charms(o, 12, [tube([(.4, 0, 0), (.4, 0, -4.4)], .28, 6, "brass") + tube([(.4, -1.3, -1.4), (.4, 1.3, -1.4)], .26, 6, "brass")], r=.16)
    bead_strings(o, (2.5,), .35)
    return dict(shirt=s, cloth=c)


@dress("lazarina gunner | kongo musketeer", "wiry", "kongo", "feathers in the hair; Lazarina flintlock, powder horn or gourd; barefoot")
def s_lazarina(o, mt="trade #8c2a24 c2=#e0d6c0 c3=#22345a style=plaid", seed=0, ragged=.25, **kw):
    c = wrap(o, mt, 4.3, seed=seed, ragged=ragged, end=24, **kw)
    kapok_charges(o, 7.75)
    neck_charms(o, 16, kinds=["claw", "horn", "claw", "packet"], n=5, seed=seed)
    bead_strings(o, (2, 4), .33, seed=seed)
    satchel(o, -1, 6.4, mt="raffia", w=15, h=15, strap=2, fringe_=8)
    anklets(o, "copper", (4, 4))
    return dict(cloth=c)


@dress("mwata yamvo swordsman | lunda courtier", "strong", "lunda", "beaded crown or feather cap; broad double-edged sword in a wide sheath below the left arm, wooden shield; barefoot")
def s_mwata(o, mt="raffia #a5703a style=kuba ink=#2e1c14", seed=0, ragged=0, hide="leopard", **kw):
    c = wrap(o, mt, 4.2, end=0, roll=0, ease=2, flare=8, full=(1.05, 1.18), seed=seed, **kw)
    o.trim(c, "hem", stuff("raffia #c9a86a"), 2.0, inset=0)
    flaps(o, [dict(at=0, width=24, hem=5.3, mat=hide, paws=10, corner=4)], 7.95, belt=None)
    o.belt(7.95, 8, "leather #5a2f1c wear=.5", thick=.7)
    bead_belt(o, 8.2, 2)
    bead_belt(o, 7.72, 2)
    o.sling(-1, 62, 8.3, 7, "leather #6b3a22 wear=.5", over=.98)
    bead_strings(o, (1.5, 3, 4.5), .36)
    neck_charms(o, 11, [claw(6, .7, "bone #e0d2ae", s) for s in (1, 1, 1, -1, -1, -1)], r=.2, spread_=.12)
    anklets(o, "copper", (8, 6), upper=2)
    rings(o, "LArm", (.80, .83), 1, 1.0, "hide #5a4028", flat=.5)
    return dict(cloth=c)


@dress("village levy | lunda bowman | kongo spearman", "wiry", "lunda", "short hair, feather; bow, spears, wicker shield; barefoot")
def s_levy(o, style="raffia", mt="raffia", seed=0, ragged=.2, arrows=True, **kw):
    if style == "strands":
        raffia_skirt(o, seed=seed, **kw)
        c = None
    elif style == "hide":
        c = flaps(o, [dict(at=0, width=28, hem=5.2, mat="beast #8a5a32", paws=9), dict(at=180, width=42, hem=4.7, mat="beast #7a4e2c under=#c9b08a", paws=12, tail=16)], seed=seed, **kw)
    else:
        c = wrap(o, mt, 4.6, end=20, roll=3.5, ragged=ragged, seed=seed, **kw)
    neck_charms(o, 9, kinds=["claw", "horn", "claw"], n=3, seed=seed)
    bead_strings(o, (1.5,), .33, seed=seed)
    rings(o, "LArm", (.88, .92), 2, .35, "copper")
    rings(o, "RLeg", (.93, .96), 3, .35, "copper")
    quiver(o, "lunda_quiver") if arrows else None
    return dict(cloth=c)


@dress("garenganze rifle | msiri's man", "average", "lunda", "straw hat or feather cap; percussion gun; barefoot")
def s_garenganze(o, mt="trade #7a2a26 c2=#e0d6c0 c3=#1f2f55 style=kanga", style="toga", second="trade #22345a c2=#d9ceb4 style=dots", seed=0, ragged=.1, **kw):
    if style == "toga":
        w = wrap(o, second, 2.8, end=0, roll=0, seed=seed)
        c = toga(o, mt, 1, 3.9, seed=seed, back=40, **kw)
    else:
        c = wrap(o, mt, 3.0, seed=seed, ragged=ragged, **kw)
        shoulder_folds(o, second, 1, back=40, seed=seed)
    kapok_charges(o, 7.8) if style != "toga" else o.sling(1, -80, 7.4, 3.5, "leather #4a2c1a")
    neck_charms(o, 9, [disc(3.6, "shell #eee7d6", 5, .5)], r=.2)                    # omande, the white shell of rank
    anklets(o, "copper", (9, 8), r=.30, spiral=True)
    return dict(cloth=c)


@dress("ox rider", "wiry", "lunda", "feathers; spear, knobbed stick; barefoot; rides an ox")
def s_ox(o, seed=0, ragged=.2, hide="cow #6a3a22 patch=#e0d6c2 cover=.3", **kw):
    c = flaps(o, [dict(at=0, width=30, hem=5.0, mat=hide, paws=0), dict(at=180, width=44, hem=4.6, mat=hide)], seed=seed)
    k = kaross(o, "beast #8a5a32 under=#c9b08a", hem="hip", paws=12, seed=seed)
    bead_strings(o, (2, 4), .35)
    anklets(o, "iron", (4, 5))
    return dict(skins=c, cape=k)


@dress("litter guard | lunda noble guard", "strong", "lunda", "feather crown; big shield, broad sword; barefoot")
def s_litter(o, mt="trade #8c2420 c2=#8c2420 style=plain", seed=0, ragged=0, **kw):
    c = wrap(o, mt, 2.8, end=34, seed=seed, **kw)
    flaps(o, [dict(at=0, width=26, hem=5.0, mat="leopard", paws=11, tail=0)], 7.95, belt="leather #4a2c1a")
    k = kaross(o, "leopard", hem="rib", paws=16, seed=seed)
    bead_strings(o, (1.5, 3, 4.5), .4)
    anklets(o, "copper", (9, 7), upper=3)
    return dict(cloth=c, cape=k)


@dress("chokwe hunter | chibinda ilunga", "strong", "lunda", "great curled head-dress of the chiefs; flintlock and staff; barefoot")
def s_chokwe(o, seed=0, ragged=.1, hide="genet", back_="leopard", **kw):
    c = flaps(o, [dict(at=0, width=30, hem=4.9, mat=hide, paws=13, tail=22, corner=5), dict(at=180, width=46, hem=4.4, mat=back_, paws=15, tail=30)], 7.55, belt="leather #4a2a18", seed=seed, **kw)
    kapok_charges(o, 7.8, "hide #4a3220")
    neck_charms(o, 20, kinds=["horn", "claw", "horn", "packet", "horn", "claw", "horn"], n=7, seed=seed)
    bead_strings(o, (2, 3.5), .36)
    satchel(o, -1, 6.5, mt="hide #6a4a2c", w=16, h=18, fringe_=9)
    a = o.sling(1, -80, 7.5, 2, "leather #3a2418")
    hang_on(o, [horn(15, 1.7, "horn #4a3626"), gourd(10)], a[1], a[2], [(np.argmin(np.linalg.norm(a[1] - o.spot(-62, 7.9)[0], axis=1)) + k * 6) / len(a[1]) for k in (0, 1)], label="horns")
    anklets(o, "brass", (6, 6), upper=2)
    return dict(skins=c)


@dress("chiwaya band | luba hunter", "wiry", "lunda", "bare head or cap; old musket, axe; barefoot")
def s_chiwaya(o, mt="trade #a89468 c2=#6a5a3a c3=#3a2f22 style=check dirt=.6", seed=0, ragged=.4, top_=False, **kw):
    c = wrap(o, mt, 3.9 + .4 * (seed % 2), seed=seed, ragged=ragged, end=22, **kw)
    if top_ or seed % 3 == 2:
        shirt(o, "cotton #b8a888 dirt=.6", "seat", .32, seed=seed, ragged=ragged)
    kapok_charges(o, 7.8)
    neck_charms(o, 14, kinds=["horn", "packet", "claw"], n=4, seed=seed)
    satchel(o, 1, 6.5, mt="hide #6a4a2c", w=14, h=15, fringe_=7)
    return dict(cloth=c)


@dress("baluba youth | jeunesse balubakat", "lean", "kongo", "painted face, feathers or leaves in the hair; bicycle chain, bow, spear, home-made gun; barefoot or rubber sandals")
def s_baluba(o, seed=0, ragged=.6, shorts="cotton #8f7f55 dirt=.6 wear=.5", shirt_="cotton #a9b0b0 dirt=.6", **kw):
    t = o.legs("shorts", stuff(shorts), h=GRID, length=.40, ease={0: 2.5, .2: 3.5, .4: 4.5}, full=(1.06, 1.12))
    c = shirt(o, shirt_, "seat", .28, seed=seed, ragged=ragged, open_=8.6) if seed % 2 == 0 else None
    raffia_skirt(o, 7.9, 24, 420, ends={-180: 1, 180: 1}, label="raffia") if seed % 2 else o.belt(7.95, 3, "leather #2a1a12 wear=.6")
    neck_charms(o, 12, kinds=["claw", "cowrie", "horn", "cowrie", "claw"], n=5, seed=seed)
    for l in ("LArm", "RArm"):
        P, D = o.ring_out(o.arm_axis(), [.36], np.linspace(-180, 180, 40, endpoint=False), 1 if l[0] == "L" else -1)
        tuft_ring(o, P[0], D[0], D[0] * .5 + (0, 0, -1), 8, 8, .3, "strand #c0a062", w=.35, seg=3, W=weights_at(o, P[0]), label="raffia")
    return dict(shorts=t, shirt=c)


@dress("trade gunner | ambriz gunner", "strong", "kongo", "head cloth; crew of a gun; barefoot")
def s_tradegun(o, seed=0, ragged=.3, **kw):
    c = wrap(o, "trade #2a3f6a c2=#d9ceb4 c3=#8c2a24 style=%s" % ("check", "stripe", "plaid")[seed % 3], 4.2, seed=seed, ragged=ragged, **kw)
    s = shirt(o, "cotton #c9bda0 dirt=.6", "seat", .5, seed=seed, ragged=ragged) if seed % 2 else None
    o.sash("waist", 8, "cotton #8c2a24", folds=4, seed=seed)
    bead_strings(o, (2,), .35)
    return dict(cloth=c, shirt=s)


# ---- Zulu
COWS = ("cow #1d1512", "cow #1d1512 patch=#e6ddcb cover=.3", "cow #5a2f1c", "cow #6a3a22 patch=#e6ddcb cover=.4 fleck=1", "cow #ddd3bf patch=#1d1512 cover=.3 fleck=1", "cow #8a6a48")


@dress("udibi runner | zulu boy", "boy", "zulu", "short hair; carries mat, head-rest, gourd; barefoot")
def s_udibi(o, seed=0, ragged=0, **kw):
    c = umutsha(o, front="genet", back=COWS[(seed + 2) % 6], length=(20, 20), width=(16, 34), hem=5.3, seed=seed, **kw)
    m = sleeping_mat(o)
    o.cord(over_shoulder(o, -1, 80, 7.3), .35, "leather #4a2c1a", True, True, label="cords", shape=o.core)
    o.put(gourd(17).scale(CM), 84, 7.35, label="gourd", upright=1)
    neck_charms(o, 4, kinds=["claw"], n=1, r=.16)
    return dict(skins=c)


@dress("john dunn's gunman | zulu hunter", "average", "zulu", "head ring or old felt hat; percussion or flintlock musket, powder horn; barefoot")
def s_dunn(o, coat="wool #3d3a3c wear=.6 dirt=.5", shirt_="cotton #c9bda0 dirt=.5", seed=0, ragged=.35, **kw):
    c = umutsha(o, back=COWS[(seed + 2) % 6], seed=seed)
    s = under(o, shirt_) if shirt_ else None
    j = jacket(o, coat, "seat", ragged=ragged, seed=seed, buttons=3, **kw)
    satchel(o, -1, 6.9, w=14, h=13, mt="leather #5a3a22 wear=.6")
    o.belt("waist", 4.5, "leather #3a2418 wear=.6") if seed % 2 else None
    return dict(skins=c, shirt=s, jacket=j)


@dress("impi | zulu warrior in full dress", "strong", "zulu", "head-dress of leopard band, ear flaps, crane or ostrich plumes; big shield, iklwa, knobkerrie; barefoot")
def s_impi(o, hair_="strand #ded4bd", back=None, seed=0, ragged=0, kilt=0, collar=True, limbs="arms knees", **kw):
    c = umutsha(o, back=back or COWS[seed % 6], sides=kilt, seed=seed, **kw)
    cow_tails(o, limbs, mt=hair_, seed=seed)
    if collar:
        tail_collar(o, mt=hair_, seed=seed)
    return dict(skins=c)


@dress("ingobamakhosi | young zulu regiment", "strong", "zulu", "otter or leopard band, ear flaps, one or two feathers; black shield with white spots, Martini-Henry, iklwa; barefoot")
def s_ingoba(o, seed=0, ragged=0, belts=True, hair_="strand #ded4bd", **kw):
    c = umutsha(o, back=COWS[(0, 1, 2)[seed % 3]], seed=seed, **kw)
    cow_tails(o, "LArm knees" if seed % 2 else "arms knees", mt=hair_, seed=seed)
    if belts:                                                   # taken from the redcoats at Isandlwana
        P, N = o.belt(7.75, 5, "leather #e4dccb wear=.5 dirt=.4", label="belt")[1:]
        b = packet(9, 7.5, 4.5, "leather #e4dccb wear=.5 dirt=.4", loop=0)
        hang_on(o, [b, b], P, N, [.42, .58], lean=0, label="pouches")
    kaross(o, "leopard", 72, "chest", 40, paws=9, seed=seed) if seed % 3 == 1 else None
    neck_charms(o, 7, kinds=["claw", "horn", "claw"], n=3, seed=seed)
    return dict(skins=c)


@dress("homestead guard | older zulu man", "old", "zulu", "head ring (isicoco); sticks, small shield; barefoot")
def s_ring(o, style="kilt", seed=0, ragged=0, **kw):
    c = umutsha(o, back=COWS[(seed + 4) % 6], sides=30 if style == "kilt" else 0, hem=4.0, seed=seed)
    if style == "blanket" or seed % 3 == 1:
        blanket(o, seed=seed, **kw)
    elif seed % 3 == 2:
        kaross(o, "beast #8a5a32 under=#c9b08a", seed=seed)
    snuff(o, 8)
    bravery_beads(o, 24)
    rings(o, "RArm", (.80, .95), 9, .42, "brass", tilt=0)
    return dict(skins=c)


@dress("usuthu horseman | zulu horseman", "average", "zulu", "wide felt hat with the red Usuthu cloth or a feather; carbine, spears; barefoot, toe in the stirrup; rider")
def s_usuthu(o, seed=0, ragged=.3, shirt_="cotton #b9ad92 dirt=.5", coat=None, **kw):
    c = umutsha(o, back=COWS[(seed + 1) % 6], hem=5.0, seed=seed)
    s = under(o, shirt_) if coat else shirt(o, shirt_, "hip", .92, ragged=ragged, seed=seed, **kw)
    j = jacket(o, coat, ragged=ragged, seed=seed) if coat else None
    bandolier(o, 1, 26)
    o.neckcloth(mat="cotton #a3241c")
    cow_tails(o, "LArm", seed=seed)
    return dict(skins=c, shirt=s, jacket=j)


@dress("zulu royal horse", "strong", "zulu", "leopard band and crane plumes; lance or rifle; rider")
def s_royal(o, seed=0, ragged=0, coat="wool #7a1f1c wear=.4", **kw):
    c = umutsha(o, front="leopard", back="leopard", width=(30, 46), hem=4.6, seed=seed)
    j = jacket(o, coat, "hip", None, False, False, 5, trim="wool #d8b24a", sleeve=.93, seed=seed, **kw)
    kaross(o, "leopard", hem="rib", seed=seed)
    cow_tails(o, "knees", seed=seed)
    bandolier(o, 1, 24)
    return dict(skins=c, jacket=j)


@dress("isigijimi | zulu skirmisher", "wiry", "zulu", "bare head or one feather; rifle, few spears; barefoot")
def s_skirmish(o, seed=0, ragged=0, **kw):
    c = umutsha(o, back=COWS[(seed + 2) % 6], n=9, spread_=30, length=(24, 30), hem=4.9, seed=seed, **kw)
    cow_tails(o, "RLeg LArm" if seed % 2 else "LArm", seed=seed)
    o.sling(1, -80, 7.4, 4, "leather #4a2c1a wear=.6")
    o.put(bag(13, 12, 5, "leather #4a2c1a wear=.6").scale(CM), -84, 7.55, label="bag", upright=.9)
    neck_charms(o, 6, kinds=["horn", "claw"], n=2, seed=seed)
    return dict(skins=c)


@dress("bambatha rebel", "average", "zulu", "white cow-tail badge (ubushokobezi) on head or hat; shield, spears, old rifle; barefoot")
def s_bambatha(o, seed=0, ragged=.55, coat="wool #4a4438 wear=.7 dirt=.6", trousers=True, shirt_="cotton #cfc4a8 dirt=.5", **kw):
    t = o.legs("trousers", "wool #5a5244 wear=.6 dirt=.6", h=GRID, length=.72 if seed % 2 else .97, ease={0: 2.5, .5: 3, 1: 3}, full=(1.05, 1.1)) if trousers else None
    s = under(o, shirt_, open_=9.6) if coat else shirt(o, shirt_, "hip", .9, open_=9.4, seed=seed, ragged=ragged)
    j = jacket(o, coat, ragged=ragged, seed=seed, **kw) if coat else None
    c = umutsha(o, back=COWS[seed % 6], hem=4.8, z=7.45, seed=seed)
    tail_collar(o, 15, tufts=16, rows=1, seed=seed)
    cow_tails(o, "RArm", seed=seed)
    return dict(trousers=t, shirt=s, jacket=j, skins=c)


@dress("stick fighter | inkatha man", "strong", "zulu", "head band with a red cloth; two sticks, small shield; barefoot or tennis shoes")
def s_stick(o, seed=0, ragged=.15, top_="cotton #b23a2c", coat=None, **kw):
    t = o.legs("shorts", "cotton #4a4a44 dirt=.4", h=GRID, length=.44, ease={0: 2.5, .44: 4}, full=(1.05, 1.1))
    s = shirt(o, top_, "hip", .28, collar=(3, 5), open_=9.2, buttons=5, seed=seed, ragged=ragged, vents=None) if top_ else None
    j = jacket(o, coat, seed=seed) if coat else None
    c = umutsha(o, back=COWS[(seed + 3) % 6], hem=4.7, z=7.45, seed=seed, **kw)
    cow_tails(o, "knees" if seed % 2 else "LArm RArm knees", seed=seed)
    bead_strings(o, (1.5, 3), .36, mats=("lacquer #a3261f rough=.3", "shell #e9e3d2", "lacquer #2f6a3c rough=.3", "lacquer #15110f rough=.3"), run=6)
    return dict(shorts=t, shirt=s, jacket=j, skins=c)


@dress("zulu gunner", "strong", "zulu", "bare head, head ring or taken forage cap; crew of a taken gun")
def s_zgun(o, seed=0, ragged=.2, coat=None, **kw):
    c = umutsha(o, back=COWS[seed % 6], seed=seed, **kw)
    j = jacket(o, "wool #8a1f1e wear=.5 dirt=.4", "hip", (4, 0), False, False, 5, trim="wool #e0d6bc", ragged=ragged, seed=seed) if coat or seed % 2 else None
    cow_tails(o, "knees", seed=seed)
    return dict(skins=c, jacket=j)
