"""Popular and indigenous dress of Latin America, 1500-1930: Mexico, Gran Colombia, Peru, Brazil, Mapuche. See GUIDE_latin.md.
o = Outfit(Body()); calzon(o); shirt(o); sash(o); cartridge_belts(o); o.dress(f)      every garment is one call and returns its Cloth, so that others can add trims.
wear(o, "zapatista") dresses a whole man (names(): all sets). woven("saltillo", red="#8c1f1e") is a material text for a woven pattern.
Lengths and widths in cm, heights as names or units, angles in degrees (0 front, 90 left): as in garment.py."""
import functools, hashlib, inspect, math, os, struct, zlib
import numpy as np
import bpy
from . import mat
from .core import *
from .core import CM
from .skin import neighbours, spread, step
from . import drape
from .drape import Cloth, clip, FABRIC
from .garment import Outfit, Z, lin, thicken, hull2
ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "art")


def RNG(seed=0):
    return np.random.default_rng(abs(int(seed)))


PAL = dict(white="#d6cdb8", cream="#c8bb9b", black="#1b1819", brown="#48331f", walnut="#573b26", umber="#30241b", grey="#746e64", ash="#9b9384", red="#7b2722", crimson="#7f2133", wine="#4c1a22", rust="#7c4428", orange="#a3532e", ochre="#9c7336",
           yellow="#b48e40", green="#3f5237", olive="#54523a", teal="#33585a", blue="#30446a", sky="#5b778e", indigo="#20293f", pink="#9e4660", violet="#4e3657", tan="#9a7a52", natural="#b0997a")


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def hue(c):
    """name of PAL or #rrggbb -> #rrggbb"""
    return PAL.get(c, c)


def col(c):
    c = hue(c).lstrip("#")
    return np.array([int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def tone(text, f=1.0, **kw):
    """the same material a little darker or lighter, or with other options: tone("cotton #ddd6c4 dirt=.4", .85, wear=.6)"""
    if text in mat.DEFINED:
        return text
    out = []
    for x in text.split():
        if x[0] == "#":
            x = "#%02x%02x%02x" % tuple(int(255 * min(1, v * f) + .5) for v in col(x))
        if x.split("=")[0] not in kw:
            out.append(x)
    return " ".join(out + ["%s=%s" % i for i in kw.items()])


def stuff(text, kind="cotton", **kw):
    """a colour ("#a02020", "red") becomes a material text of this kind; whole material texts stay"""
    if text in mat.DEFINED or (" " in text and text.split()[0] in mat.KINDS) or text in mat.KINDS:
        return text
    return " ".join([kind, hue(text)] + ["%s=%s" % i for i in kw.items()])


def vnoise(P, size=1.0, seed=0):
    """soft random field 0..1 with lumps of about size (same units as P)"""
    q = np.asarray(P, float) / size + seed * 17.31
    i = np.floor(q)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0
    for k in np.ndindex(*(2,) * q.shape[1]):
        h = np.modf(np.abs(np.sin((i + k) @ np.array([12.9898, 78.233, 37.719])[:q.shape[1]] + seed)) * 43758.5453)[0]
        out = out + h * np.prod(np.where(np.array(k), f, 1 - f), 1)
    return out


# ================================================================ the loom: woven patterns
class Loom:
    """a woven piece of w x h cm drawn dot by dot (px per cm). x across, y along, both from the middle, in cm. Colours: names of PAL or #rrggbb"""

    def __init__(self, w, h, ground="brown", px=5):
        self.w, self.h, self.px = w, h, px
        self.W, self.H = int(round(w * px)), int(round(h * px))
        self.a = np.empty((self.H, self.W, 3))
        self.a[:] = col(ground)
        self.x, self.y = (np.arange(self.W) + .5) / px - w / 2, (np.arange(self.H) + .5) / px - h / 2

    def paint(self, m, c):
        self.a[np.broadcast_to(m, (self.H, self.W))] = col(c)
        return self

    def stripes(self, spec, at=0.0, lying=False, both=False):
        """neighbouring stripes [(colour, cm), ...] from the place at upwards; colour None: left out; both: mirrored to the other half too"""
        t = (self.y[:, None] if lying else self.x[None])
        for s in ((1, -1) if both else (1,)):
            p = at
            for c, w in spec:
                if c:
                    self.paint((t * s >= p) & (t * s < p + w), c)
                p += w
        return self

    def band(self, rows, colors, at, width, cell=None, lying=False, both=False, shift=0):
        """a design written as text (one letter per stitch, "." = ground) repeated along the cloth, filling a stripe of this width that starts at at. cell: cm of one row"""
        R = rows.split() if isinstance(rows, str) else rows
        n = max(map(len, R))
        A = np.array([[ord(ch) for ch in r.ljust(n, ".")] for r in R])
        u, v = (self.y, self.x) if lying else (self.x, self.y)
        cell = cell or width / n
        for s in ((1, -1) if both else (1,)):
            i = np.floor((u * s - at) / width * n).astype(int)
            on = (i >= 0) & (i < n)
            j = np.floor(v / cell).astype(int) + shift
            m = A[np.mod(j, len(R))[:, None], np.clip(i, 0, n - 1)[None]] if not lying else A[np.mod(j, len(R))[None], np.clip(i, 0, n - 1)[:, None]]
            for ch, c in colors.items():
                if c:
                    self.paint((m == ord(ch)) & (on[None] if not lying else on[:, None]), c)
        return self

    def yarn(self, faced="warp", rough=.07, seed=0):
        """uneven hand-spun, hand-dyed threads"""
        r = RNG(seed)
        n, k = (self.W, self.H) if faced == "warp" else (self.H, self.W)
        soft = lambda q, m: np.convolve(np.pad(q, m, "wrap"), np.ones(2 * m + 1) / (2 * m + 1), "valid")
        t = 1 + rough * (.55 * r.normal(0, 1, n) + 1.6 * soft(r.normal(0, 1, n), 3) + 5 * soft(r.normal(0, 1, n), 24))
        h = r.normal(0, 1, (n, k // 5 + 2))
        h = np.repeat(h, 5, 1)[:, :k] * rough * .5
        f = (t[:, None] + h)
        self.a = np.clip(self.a * (f.T if faced == "warp" else f)[..., None], 0, 1)
        return self


STEP = "...x... ..xxx.. .xx.xx. xx.x.xx .xx.xx. ..xxx.. ...x..."
MOTIF = dict(                                                   # small Andean designs, one letter per stitch
    zigzag="x....x .x..x. ..xx.. .x..x. x....x", tooth="x..... xx.... xxx... xxxx.. xxx... xx....", eye="...... .xxxx. .x..x. .x..x. .xxxx. ......", eyes=".xxx. x...x x.o.x x...x .xxx. .....",
    hook="xxxx.. x..x.. x.xx.. x..... xxxxxx .....x ..xx.x ..x..x ..xxxx ......", ess="xxxxx x.... x.xxx x.x.x ..x.x xxx.x ....x xxxxx .....", diamond="...x... ..xox.. .xooox. xoo.oox .xooox. ..xox.. ...x...", chain="..x.. .xox. xo.ox .xox. ..x..",
    cross="..... ..x.. .xox. xoxox .xox. ..x.. .....", wave="xx.... .xx... ..xx.. ...xx. ....xx ...xx. ..xx.. .xx...", star="...x... x..x..x .x.x.x. ..xxx.. xxxoxxx ..xxx.. .x.x.x. x..x..x ...x... .......", bird="...... .xx... xxo... .xxxx. ..xxxx ..xxx. ...x.. ..xx.. ......",
    steps="x....... xxx..... xxxxx... xxxxxxx. xxxxx... xxx..... x.......", llama="........ .x...... .xx..... .x...... .xxxxxx. .xxxxxx. ..xxxxx. ..x...x. ..x...x. ........", man="...... ..xx.. ..xx.. xxxxxx x.xx.x ..xx.. ..xx.. .x..x. .x..x. ......")


def lozenge(L, x, y, wx, wy, rings, cell=(1.0, .5), m=True):
    """stepped concentric lozenges (serrated, as in tapestry weave) round the points x, y; rings = colours from the middle outwards, each (colour, share of the radius) or a colour"""
    i, j = np.floor((L.x - x) / cell[0] + .5)[None], np.floor((L.y - y) / cell[1] + .5)[:, None]
    d = np.abs(i) * cell[0] / wx + np.abs(j) * cell[1] / wy
    at = 0.0
    for r in rings:
        c, w = r if isinstance(r, tuple) else (r, 1 / len(rings))
        L.paint((d >= at - 1e-6) & (d < at + w - 1e-6) & m, c)
        at += w
    return L


def w_stripes(spec="black 2.2 cream 1.4", w=0, h=200, px=5, lying=0, faced="warp", edge=None, seed=0):
    """plain stripes: spec = "colour cm colour cm ..." repeated; lying=1: across the cloth"""
    s = spec.split()
    s = [(s[i], float(s[i + 1])) for i in range(0, len(s), 2)]
    t = sum(q for _, q in s)
    w = w or max(1, round(120 / t)) * t
    L = Loom(w, h, s[0][0], px) if not lying else Loom(w, max(1, round(h / t)) * t, s[0][0], px)
    n = int((L.h if lying else L.w) / t) + 1
    for i in range(-n, n + 1):
        L.stripes(s, i * t - (L.h if lying else L.w) / 2, bool(lying))
    if edge:
        L.stripes([(edge, 2.0)], L.h / 2 - 2.0, True, True)
    return L.yarn("weft" if lying else faced, seed=seed)


def w_saltillo(ground="indigo", red="crimson", light="white", gold="yellow", green="green", dark="black", w=112, h=216, diamond=1, seed=0):
    """classic Saltillo sarape: great serrated lozenge round the neck, field of small lozenges in upright rows, framed border"""
    L = Loom(w, h, ground, 5)
    X, Y = np.meshgrid(L.x, L.y)
    C = [red, light, dark, gold, red, green, light, ground]
    i, j = np.floor(L.x / .8 + .5)[None], np.floor(L.y / .5 + .5)[:, None]
    column = np.floor((i + 5) / 10).astype(int)
    d = np.abs(np.mod(i + 5, 10) - 5) + np.abs(np.mod(j + 7 * column, 14) - 7) * .72
    k = np.mod((d + np.mod(column, 4) * 2).astype(int), len(C))
    for n, c in enumerate(C):
        L.paint(k == n, c)
    if diamond:
        lozenge(L, 0, 0, 40, 74, [(ground, .10), (light, .05), (red, .08), (gold, .04), (dark, .05), (red, .09), (light, .05), (green, .06), (gold, .04), (ground, .10), (light, .04), (red, .10), (dark, .05), (gold, .04), (red, .06), (light, .05)], (1.2, .9))
    for t, W in ((L.x[None], w), (L.y[:, None], h)):
        e = W / 2 - np.abs(t)
        o = L.y[:, None] if t.shape[0] == 1 else L.x[None]
        z = np.abs(np.mod(np.floor(o / .8), 14) - 7) * .9
        L.paint(e < 9.6, ground), L.paint((e < 9.6) & (np.abs(e - 1.8 - z) < 1.1), light), L.paint((e < 9.6) & (e - 1.8 - z > 1.1) & (e - 1.8 - z < 2.6), red), L.paint((e < 9.6) & (e - 1.8 - z < -1.1), gold)
        L.paint((e < 10.4) & (e >= 9.6), light), L.paint((e < 1.4), dark)
    return L.yarn("weft", .08, seed)


def w_jorongo(ground="umber", bands="cream", accent="red", second="indigo", w=112, h=200, diamond=1, seed=0):
    """country sarape: dark natural wool with cross bands at both ends and a small stepped lozenge round the neck"""
    L = Loom(w, h, ground, 5)
    B = [(bands, .8), (None, .8), (accent, 2.4), (bands, .6), (second, 3.2), (bands, .6), (accent, 2.4), (None, .8), (bands, .8)]
    n = sum(q for _, q in B)
    L.stripes(B, h / 2 - 10 - n, True, True).stripes([(bands, .6), (None, 1.2), (bands, .6)], h / 2 - 16 - n - 4, True, True).stripes([(bands, .7), (None, 1.0), (accent, 1.2), (None, 1.0), (bands, .7)], h / 2 - 38 - n, True, True)
    L.band(MOTIF["diamond"], dict(x=bands, o=accent), h / 2 - 9.0 - n * .5 - 1.6, 5.2, .9, True, True)
    if diamond:
        lozenge(L, 0, 0, 21, 26, [(ground, .3), (bands, .08), (accent, .16), (bands, .06), (second, .16), (ground, .06), (accent, .10), (bands, .08)], (1.4, 1.0))
    return L.yarn("weft", .10, seed)


def w_ruana(ground="grey", edge="black", line="ash", w=140, h=170, check=0, seed=0, lines=4):
    """heavy mountain wool: one colour with a few thin lines near the borders, or a faint check"""
    L = Loom(w, h, ground, 4)
    for t in (True, False):
        s = (h if t else w) / 2
        for i in range(lines):
            L.stripes([(line, .5 if i % 2 else 1.1)], s - 9 - i * 2.6, t, True)
        if check:
            for i in np.arange(-s, s, 9.0):
                L.stripes([(line, .45)], i, t)
        L.stripes([(edge, 1.6)], s - 1.6, t, True)
    return L.yarn("weft", .10, seed)


def w_andes(ground="walnut", band="red", light="white", accent="yellow", second="green", dark="black", motifs="diamond hook zigzag", bands=3, wide=5.2, w=132, h=170, fine=1, seed=0):
    """Andean poncho: plain upright stripes of dark wool between narrow bands with woven designs, bordered by fine stripes"""
    L = Loom(w, h, ground, 5)
    m = motifs.split()
    gap = (w / 2) / bands
    f = [(light, .4), (dark, .5), (accent, .5), (dark, .4), (second, .9), (light, .4), (band, 1.2)] if fine else [(band, .8), (light, .3)]
    n = sum(q for _, q in f)
    for i in range(bands):
        c = gap * (i + .62)
        L.stripes(f, c - wide / 2 - n, False, True).stripes([(band, wide)], c - wide / 2, False, True).stripes(f[::-1], c + wide / 2, False, True)
        L.band(MOTIF[m[i % len(m)]], dict(x=light, o=[accent, second][i % 2]), c - wide / 2 + .5, wide - 1.0, .62, False, True)
    if fine:
        L.stripes([(band, .5), (None, 1.2), (light, .3), (None, 1.2), (band, .5)], .8, False, True)
    L.stripes([(band, 1.0), (light, .4)], w / 2 - 1.6, False, True).stripes([(band, 1.0)], h / 2 - 1.0, True, True)
    return L.yarn("warp", .09, seed)


def w_makun(ground="indigo", light="white", core="red", line="red", columns=2, cross=15.0, w=136, h=172, plain=0, seed=0, dark="black"):
    """Mapuche poncho (makuñ): upright rows of stepped crosses, reserved from the dye, between thin stripes. plain=1: a single row on each side"""
    L = Loom(w, h, ground, 5)
    gap = w / 2 / (columns + .15)
    cw = min(gap * .66, cross * .9)
    for k in range(1 if not plain else columns, columns + 1):
        c = gap * (k - .45)
        for s in (1, -1):
            s_ = np.abs(L.x - s * c)[None] < cw / 2 + .3
            L.paint(s_, dark)
            for y in np.arange(-math.ceil(h / 2 / cross) - 1, math.ceil(h / 2 / cross) + 2):
                lozenge(L, s * c, (y + .5) * cross, cw / 2 + .8, cross / 2 + .6, [(core, .16), (light, .16), (dark, .17), (light, .25), (dark, .1)], (1.25, 1.25), s_)
        L.stripes([(line, .9), (light, .45), (dark, .9), (light, .45), (line, .9)], c + cw / 2 + .6, False, True).stripes([(line, .9), (light, .45), (dark, .9), (light, .45), (line, .9)], c - cw / 2 - 4.2, False, True)
    L.stripes([(line, 1.4), (light, .4)], w / 2 - 1.8, False, True).stripes([(line, 1.2)], h / 2 - 1.2, True, True)
    return L.yarn("warp", .07, seed)


def w_manta(ground="black", light="ash", accent="red", second="grey", w=136, h=160, groups=3, seed=0):
    """horseman's manta of Chile and Argentina: groups of fine stripes on dark wool"""
    L = Loom(w, h, ground, 5)
    g = [(light, .5), (None, .6), (light, .5), (accent, 1.3), (light, .5), (second, 2.4), (light, .5), (accent, 1.3), (light, .5), (None, .6), (light, .5)]
    n = sum(q for _, q in g)
    for i in range(groups):
        L.stripes(g, (w / 2) / groups * (i + .55) - n / 2, False, True)
    L.stripes([(accent, 1.4)], w / 2 - 1.4, False, True).stripes([(accent, 1.4)], h / 2 - 1.4, True, True)
    return L.yarn("warp", .08, seed)


def w_pampa(ground="ash", dark="black", light="white", accent="red", second="indigo", w=130, h=120, seed=0):
    """chiripá and ponchos of the pampa: grey-brown wool with broad figured borders of zigzag, dots and stepped lozenges"""
    L = Loom(w, h, ground, 5)
    for a in (10, 32):
        L.stripes([(dark, .6), (light, .5), (accent, 1.0), (light, .5), (dark, 7.0), (light, .5), (accent, 1.0), (light, .5), (dark, .6)], h / 2 - a - 11.6, True, True)
        L.band(MOTIF["steps"] if a == 32 else MOTIF["diamond"], dict(x=light, o=second), h / 2 - a - 8.9, 6.2, .9, True, True)
    for a in (24.5, 48):
        L.stripes([(dark, .5), (None, .7), (light, .5), (None, .7), (dark, .5)], h / 2 - a - 3, True, True)
    L.stripes([(dark, 1.0)], h / 2 - 1.0, True, True)
    return L.yarn("weft", .09, seed)


def tocapu(k, colors, seed=0):
    """n-th little square design (8 x 8 stitches) of Inca tapestry"""
    r = RNG(seed * 101 + k)
    i, j = np.mgrid[0:8, 0:8]
    c = r.permutation(len(colors))[:4]
    t = k % 9
    f = np.maximum(np.abs(i - 3.5), np.abs(j - 3.5)).astype(int)
    m = [((i // 4) + (j // 4)) % 2, f, (i + j) // 3 % 3, np.where((np.abs(i - 3.5) < 1) | (np.abs(j - 3.5) < 1), 1, 0) + (f == 3) * 2, np.where(((i % 4 == 1) | (i % 4 == 2)) & ((j % 4 == 1) | (j % 4 == 2)), 1, 0), np.where(np.abs(i - j) < 2, 1, np.where((i // 4 + j // 4) % 2, 2, 0)),
         j // 2 % 2 + (f == 3) * 1, np.where(np.abs(i - j) + 0 < 1, 1, np.where(np.abs(i + j - 7) < 1, 1, 0)) + (f == 3) * 2, np.where((f == 2) | ((f == 0)), 1, 0)][t]
    return c[np.mod(m, 4)]


def w_uncu(kind="chess", red="red", dark="black", light="white", gold="yellow", blue="indigo", w=132, h=96, cell=10.5, seed=3):
    """Inca tunic: chess (chequered with a stepped red yoke, the army's), key (square key design), tocapu (full of little squares), band (plain with a band of squares at the waist and a border: ground = red),
    plain (two broad stripes at the border). x runs once round the body, y from the hem (-h/2) to the shoulders (h/2)"""
    L = Loom(w, h, red, 5)
    up = L.y[:, None] + h / 2
    C = [red, gold, dark, light, blue]
    n = max(4, int(round(w / cell / 2)) * 2)
    cw = w / n
    i, j = np.floor((L.x + w / 2) / cw).astype(int)[None], np.floor((h - up) / cw).astype(int)
    fx, fy = np.mod(L.x + w / 2, cw)[None] / cw, np.mod(h - up, cw) / cw
    if kind in ("chess", "key"):
        odd = (i + j) % 2 == 0
        L.paint(True, dark if kind == "chess" else gold), L.paint(odd, light if kind == "chess" else red)
        if kind == "key":
            a, b = (red, gold)
            for m, c in ((odd, b), (~odd, a)):
                q = (np.abs(fx - .5) < .34) & (np.abs(fy - .5) < .34)
                L.paint(m & q, c), L.paint(m & (np.abs(fx - fy) < .10) & q, a if c == b else b), L.paint(m & (np.abs(fx - .68) < .12) & (np.abs(fy - .30) < .12), a if c == b else b), L.paint(m & (np.abs(fx - .32) < .12) & (np.abs(fy - .70) < .12), a if c == b else b)
    s = np.abs(np.mod(L.x + w / 4, w / 2) - w / 4)[None]          # distance from the middle of the front or of the back
    if kind == "chess":                                           # stepped yoke: a triangle from the shoulders to the breast bone
        k = cw / 2
        L.paint(np.floor(s / k) + np.floor((h - up) / k) < round(33 / k), red)
    if kind == "tocapu":
        for a in range(n):
            for b in range(int(h / cw) + 1):
                T = tocapu(int(RNG(seed + a * 31 + b).integers(0, 90)), C, seed)
                m = (i == a) & (j == b)
                q = T[np.clip((fy * 8).astype(int), 0, 7), np.clip((fx * 8).astype(int), 0, 7)] if fy.shape[1] == 1 and False else T[np.broadcast_to(np.clip((fy * 8).astype(int), 0, 7), (L.H, L.W)), np.broadcast_to(np.clip((fx * 8).astype(int), 0, 7), (L.H, L.W))]
                for z, c in enumerate(C):
                    L.paint(m & (q == z), c)
    if kind == "band":
        cw = w / 18
        for y0, r in ((h * .47, 2), (0, 1)):
            for b in range(r):
                for a in range(18):
                    T = tocapu(int(RNG(seed + a * 31 + b * 7 + int(y0)).integers(0, 90)), [gold, dark, light, blue, "wine"], seed)
                    ix, iy = np.floor((L.x + w / 2 - a * cw) / cw * 8).astype(int), np.floor((L.y + h / 2 - y0 - 1.0 - b * cw) / cw * 8).astype(int)
                    m = ((ix >= 0) & (ix < 8))[None] & ((iy >= 0) & (iy < 8))[:, None]
                    q = T[np.clip(iy, 0, 7)][:, np.clip(ix, 0, 7)]
                    for z, c in enumerate([gold, dark, light, blue, "wine"]):
                        L.paint(m & (q == z), c)
            L.paint(np.abs(up - y0 - .5) < .5, gold), L.paint(np.abs(up - y0 - 1.5 - r * cw) < .5, gold)
    if kind == "plain":
        for y0, c, t in ((2.0, gold, 2.4), (5.2, dark, 1.2), (7.2, gold, .8)):
            L.paint((up > y0) & (up < y0 + t), c)
    hem = [gold, red, dark, blue]
    if kind != "band":
        L.paint(up < 1.6, hem[0])
        for a, c in enumerate(hem):
            L.paint((up < 1.6) & (np.mod(np.floor((L.x[None] + up * .8) / 1.5), 4) == a), c)
    return L.yarn("weft", .07, seed)


def w_chumpi(ground="red", light="white", accent="yellow", second="green", dark="black", motif="diamond", w=6.5, h=48, seed=0):
    """woven belt: one design along the middle between fine edge stripes"""
    L = Loom(w, h, dark, 14)
    e = w * .16
    L.stripes([(second, e * .35), (light, e * .2), (accent, e * .45)], w / 2 - e, False, True).stripes([(ground, w - 2 * e)], -w / 2 + e)
    n = [motif] if " " not in motif else motif.split()
    k = max(1, round(h / 16))
    for i in range(k):
        q = MOTIF[n[i % len(n)]]
        t = max(map(len, q.split()))
        on = np.floor((L.y + h / 2) / (h / k)) == i
        keep = L.a.copy()
        L.band(q, dict(x=light, o=accent), -w / 2 + e + .25, w - 2 * e - .5, (w - 2 * e) / t * .95)
        L.a = np.where(on[:, None, None], L.a, keep)
        L.stripes([(dark, .4), (accent, .4), (dark, .4)], -h / 2 + i * h / k - .6, True)
    return L.yarn("warp", .06, seed)


def w_trariwe(ground="white", figure="red", dark="black", w=9, h=60, seed=0):
    """Mapuche belt: large dark red figures (kneeling men, stepped hooks) on white, black borders with teeth"""
    L = Loom(w, h, ground, 12)
    L.stripes([(dark, 1.0)], w / 2 - 1.0, False, True).stripes([(figure, .5)], w / 2 - 1.6, False, True)
    F = ("....xx.... ...xxxx... x..xxxx..x xx..xx..xx .xxxxxxxx. ..xxxxxx.. ....xx.... ..xxxxxx.. .xx.xx.xx. xx..xx..xx xxx.xx.xxx .......... ", "....xx.... ...xoox... ..xo..ox.. .xo.xx.ox. xo.xxxx.ox .xo.xx.ox. ..xo..ox.. ...xoox... ....xx.... .......... ")
    k = 6
    for i in range(k):
        on = np.floor((L.y + h / 2) / (h / k)) == i
        keep = L.a.copy()
        L.band(F[i % 2], dict(x=figure, o=dark), -w / 2 + 1.7, w - 3.4, h / k / (12 if i % 2 == 0 else 10))
        L.a = np.where(on[:, None, None], L.a, keep)
        L.stripes([(figure, .35), (None, .3), (figure, .35)], -h / 2 + i * h / k - .5, True)
    return L.yarn("warp", .06, seed)


def w_rebozo(ground="indigo", light="ash", w=70, h=180, seed=0):
    """shawl with flecks tied off before dyeing"""
    L = Loom(w, h, ground, 6)
    r = RNG(seed)
    p = np.floor(L.x / 1.6).astype(int)
    q = (np.mod(L.y[:, None] * .9 + r.uniform(0, 9, p.max() - p.min() + 1)[p - p.min()][None] * .3 + (p % 2)[None] * 2.0, 4.0) < 1.1) & (np.mod(L.x, 1.6)[None] < .9)
    L.paint(q & (np.mod(p, 7) < 5)[None], light)
    return L.yarn("warp", .10, seed)


def w_check(ground="white", line="blue", second=None, size=3.0, thin=.8, w=0, h=0, seed=0):
    """checked or window-pane cotton for shirts and kerchiefs"""
    w = h = w or size * 12
    L = Loom(w, h, ground, 8)
    a = (np.mod(L.x, size) < thin)[None], (np.mod(L.y, size) < thin)[:, None]
    g, l = L.a.copy(), col(line)
    L.a = np.where((a[0] | a[1])[..., None], (g + l) / 2, L.a)
    L.a = np.where((a[0] & a[1])[..., None], l, L.a)
    if second:
        L.paint((np.mod(L.x + size / 2, size) < .3)[None] | (np.mod(L.y + size / 2, size) < .3)[:, None], second)
    return L.yarn("warp", .04, seed)


def w_paliacate(ground="red", light="white", dark="black", w=56, h=56, seed=0):
    """printed kerchief: dots and drops with a border"""
    L = Loom(w, h, ground, 8)
    X, Y = np.meshgrid(L.x, L.y)
    a, b = np.mod(X, 4) - 2, np.mod(Y + 2 * (np.floor(X / 4) % 2), 4) - 2
    r = np.hypot(a, b)
    L.paint(r < .45, light), L.paint((r > .8) & (r < 1.0), dark)
    e = w / 2 - np.maximum(np.abs(X), np.abs(Y))
    L.paint(e < 6, ground), L.paint((e > 5.4) & (e < 6), light), L.paint((e > 1.0) & (e < 1.5), light)
    q = np.where(np.abs(X) > np.abs(Y), Y, X)
    L.paint((np.hypot(np.mod(q, 3) - 1.5, e - 3.4) < 1.0), light), L.paint((np.hypot(np.mod(q, 3) - 1.5, e - 3.4) < .5), dark)
    return L.yarn("warp", .04, seed)


LOOK = dict(rebozo="cotton", check="cotton", paliacate="cotton", stripes="wool", quilt="cotton", ends="cotton", hide="hide")
DEFINED = mat.DEFINED


def png(path_, x):
    q = np.clip(np.asarray(x) * 255 + .5, 0, 255).astype(np.uint8)[::-1]
    h, w, c = q.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), q.reshape(h, -1)], 1).tobytes()
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    tmp = "%s.%d" % (path_, os.getpid())
    with open(tmp, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2 if c == 3 else 6, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b""))
    try:
        os.replace(tmp, path_)
    except OSError:                                             # another job is reading the same picture
        os.remove(tmp)
    return path_


def woven(pattern="saltillo", look=None, dirt=.3, wear=.3, turn=0, **kw):
    """material text of a woven pattern (PATTERNS: saltillo jorongo ruana andes makun manta pampa uncu chumpi trariwe rebozo check paliacate stripes) in your colours: woven("andes", ground="black", band="crimson").
    look: wool, cotton, silk (default by pattern); turn=90: the pattern lies across. It needs a uv in real lengths from the middle of the cloth: the garments of this module make one (flat=...)"""
    fn = globals()["w_" + pattern]
    key = hashlib.md5(repr((pattern, sorted(kw.items()), inspect.getsource(fn), inspect.getsource(Loom), sorted(PAL.items()))).encode()).hexdigest()[:10]
    f = os.path.join(ART, "wl_%s_%s.png" % (pattern, key))
    look = look or LOOK.get(pattern, "wool")
    name = "woven %s %s %s %g %g %g" % (pattern, key, look, dirt, wear, turn)
    if name not in mat.DEFINED:
        L = fn(**kw)
        if not os.path.exists(f):
            os.makedirs(ART, exist_ok=True)
            png(f, L.a)
        define(name, functools.partial(_wovenmat, file=f, w=L.w, h=L.h, look=look, dirt=dirt, wear=wear, turn=turn))
        SIZES[name] = (L.w, L.h)
    return name


SIZES = {}


def define(name, fn):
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


def _picture(n, file, w, h, turn=0, ext="REPEAT"):
    uv = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.uv((1 / (w * CM), 1 / (h * CM)), math.radians(turn)), i1=(.5, .5, 0))
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = bpy.data.images.load(file, check_existing=True), ext
    n.t.links.new(uv, t.inputs[0])
    return t.outputs


def _wovenmat(name, file, w, h, look="wool", dirt=.3, wear=.3, turn=0, seed=0, relief=1.0):
    S = dict(wool=(.94, .45, 9.0, .5, .55), cotton=(.86, .15, 11.0, .3, .3), silk=(.45, .3, 12.0, .1, .1), hide=(.66, .05, 9.0, 0, 1.1), felt=(.97, .5, 7.0, .3, .8))[look]
    n = mat.Net(name)
    c = _picture(n, file, w, h, turn)[0]
    big, fine = n.noise(.55, 4, .6, seed=seed), n.noise(9, 4, .7, seed=seed + 1)
    f = n.math("MULTIPLY", n.ramp(big, .3, .7, .80, 1.10), n.ramp(fine, .35, .75, 1.05, .86))
    cl = n.mix(1.0, c, f, "MULTIPLY")
    cl = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear), cl, n.mix(.35, n.mix(1.0, c, (1.45, 1.45, 1.45), "MULTIPLY"), (.42, .38, .32)))
    cl = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .45), cl, n.mix(1.0, c, (.45, .45, .45), "MULTIPLY"))
    cl = mat.grime(n, cl, dirt, seed)
    u = n.uv(1.0)
    rib = n.math("MULTIPLY", n.wave(S[2], u, "X", .6), n.wave(S[2] * .55, u, "Y", .6))
    nm = n.bump(n.math("ADD", n.math("MULTIPLY", rib, S[3] * relief), n.math("MULTIPLY", n.noise(55, 3, .7, seed=seed), .5 * S[4])), .4, .013)
    nm = n.bump(n.noise(2.2, 5, .55, dist=.6, seed=seed + 5), .25, .1, nm)
    return n.finish(cl, S[0], 0, nm, Sheen_Weight=S[1] * .4, Sheen_Roughness=.45, Specular_IOR_Level=.22)


# ================================================================ hooks into the cloth engine
FACES = 7000


def jag(P, depth=4.0, seed=0):
    """how far (units) a worn edge is torn away: soft waves, frayed teeth and a few deep notches"""
    a, b, c = vnoise(P, .9, seed), vnoise(P, .28, seed + 3), vnoise(P * (1, 1, .35), .55, seed + 7)
    return depth * CM * (.55 * a + .35 * np.abs(b - .5) * 2 + 1.3 * np.clip(c - .72, 0, 1) / .28)


def jaw(P):
    """> 0 at the throat and below the chin, where the shell of a garment would climb up to the face"""
    x, z = P[:, 0], P[:, 2]
    return np.maximum(z - 11.22, np.maximum(np.minimum(z - 11.02, x - .44), np.minimum(z - 10.76, x - .82)))


def make(o, how, *a, cuts=None, slits=None, rag=None, holes=0.0, flat=None, after=None, seed=0, **k):
    """calls a garment method of o ("top" "legs" "skirt" "cape" "poncho" "mantle") with more than it offers. cuts = {edge: fn(P, old)}: changes or adds a cut (old: distance of the engine's cut, > 0 is gone);
    slits = {name: fn(P)}: slits that are open while the cloth falls; rag = {edge: cm} torn edges; holes 0..1: worn holes; flat = fn(o, c): own uv; after = fn(o, c): changes the draped cloth before it is put on"""
    base, own = type(o).make, k.pop("fabric", None)

    def mine(label, m, fabric, hull, lo, hi, cut, sl, grow, pin, axes, *r, wear=True, **kk):
        fabric = own or fabric
        cut, sl = dict(cut), dict(sl)
        for n, fn in (cuts or {}).items():
            old = cut.get(n) or sl.get(n)
            (sl if n in sl else cut)[n] = lambda P, fn=fn, old=old: fn(P, old(P) if old else np.full(len(P), -1.0))
        sl.update(slits or {})
        for n, d in (rag or {}).items():
            for t in (cut, sl):
                if n in t:
                    t[n] = lambda P, old=t[n], d=d: old(P) + jag(P, d, seed)
        if holes:
            cut["holes"] = lambda P: (vnoise(P * (1, 1, 1.9), .62, seed + 5) + .22 * (vnoise(P, .16, seed + 8) - .5) + .18 * vnoise(P, 1.6, seed + 6) - (1.06 - .13 * holes)) * .5 - 3 * np.clip(np.where(P[:, 2] > 9, P[:, 2] - 10.0, .35 - np.abs(P[:, 2] - 8.0)), 0, 1)
        if "neck" in cut:                                        # the shell also runs along the underside of the jaw: a bridge of cloth up to it falls down as a crumpled tuft
            cut["neck"] = lambda P, old=cut["neck"]: np.maximum(old(P), jaw(P))
        cover, only = r[3] if len(r) > 3 else True, kk.get("trunk_only", False)
        c = base(o, label, m, fabric, hull, lo, hi, cut, sl, grow, pin, axes, *r, wear=False, **kk)
        if flat:
            flat(o, c)
        if after:
            after(o, c)
        if wear:
            type(o).wear(o, c, cover=cover and not holes, trunk_only=only)
        return c
    o.make, faces = mine, drape.BODY
    drape.BODY = max(faces, FACES)                               # a coarser body reaches through pinned necklines and tears them
    k.setdefault("h", .15)
    try:
        return getattr(o, how)(*a, **k)
    finally:
        del o.make
        drape.BODY = faces


def ridge(o, y):
    """height and x of the line over shoulders and arms at the sideways distance |y|"""
    A = o.arm_axis()
    return lin(y, [(0, 10.85), (A[0][1], A[0][2] + .42), (A[1][1], A[1][2] + .40), (A[2][1], A[2][2] + .36)]), lin(y, [(0, 0), (A[0][1], A[0][0]), (A[1][1], A[1][0]), (A[2][1], A[2][0])])


def flat_poncho(o, c):
    """uv of a rectangle with a hole for the head: across from left to right, along from back to front, 0 on the shoulders"""
    B = c.part.at["base"]
    zr, xr = ridge(o, np.abs(B[:, 1]))
    dx, dz = B[:, 0] - xr, np.maximum(zr - B[:, 2], 0)
    c.part.uv = np.stack([B[:, 1], np.sign(dx) * np.hypot(dx, dz)], 1)[c.part.lv]


def girth_of(o, c, z=7.6):
    """length round the shell of c at height z, in cm, and the table angle -> way round (units)"""
    a = np.radians(np.linspace(-180, 180, 73))
    xf, xb, yw = (np.interp(z, o.zz, s) for s in o._shell)
    q = 2 / 2.3
    p = np.stack([(xf - xb) / 2 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** q, yw * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** q], 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return s[-1] / CM, (np.degrees(np.arctan2(p[:, 1], p[:, 0])), s - s[-1] / 2)


def flat_tube(o, c, low=None, h=None, middle=0, z=7.6, sleeveless=True, w=None):
    """uv of a cloth sewn into a tube (tunics, skirts, capes): once round the body from the middle (0 front, 180 back), and up from the lower edge low; h: height of the pattern in cm (its middle lies at uv 0);
    w: width of a pattern (cm) that shall close exactly behind"""
    p = c.part
    B, own = p.at["base"][p.lv], np.repeat(np.arange(len(p.fs) - 1), np.diff(p.fs))
    G, (ta, ts) = girth_of(o, c, z)
    mid = (np.interp(B[:, 2], o.zz, o._shell[0]) + np.interp(B[:, 2], o.zz, o._shell[1])) / 2
    x, y = B[:, 0] - mid, B[:, 1]
    cs, sn = np.cos(math.radians(middle)), np.sin(math.radians(middle))
    a = np.degrees(np.arctan2(y * cs - x * sn, x * cs + y * sn))
    ca = np.degrees(np.arctan2(np.add.reduceat(np.sin(np.radians(a)), p.fs[:-1]), np.add.reduceat(np.cos(np.radians(a)), p.fs[:-1])))[own]
    k = np.round((ca - a) / 360)
    u = np.interp(a, ta, ts) + k * G * CM
    zr, xr = ridge(o, np.abs(y))
    if sleeveless:                                              # on the shoulders the cloth is as wide as it is cut
        front = (np.abs(ca) < 90) if not middle else (np.abs(ca) > 90)
        f = (step(B[:, 2], 8.3, 9.7))
        half = G * CM / 2 * np.where(ca >= 0, 1, -1)
        s = -1 if middle else 1
        flat = np.where(np.abs(ca) < 90, y * s, half - y * s)
        u = u * (1 - f) + flat * f
    low = Z(low) if low is not None else B[:, 2].min()
    v = np.maximum(zr - low, 0) - np.hypot(np.maximum(zr - B[:, 2], 0), (B[:, 0] - xr) * step(B[:, 2], 8.0, 10.0)) if sleeveless else B[:, 2] - low
    if w:
        u = u * w / G
    p.uv = np.stack([u, v - (h or 0) * CM / 2], 1)
    return G


# ================================================================ small parts laid along the cloth
def many(t, P, X, Y, Zz, w=None, size=None, tint=0.0, seed=0):
    """copies of the part t (cm) at places P with the axes X, Y, Zz (n, 3); w: weights of the places; size: factor per copy"""
    P = np.asarray(P, float).reshape(-1, 3)
    n, m = len(P), len(t.v)
    if not n:
        return Part(np.zeros((0, 3)), lv=[], fs=[0])
    k = np.broadcast_to(np.asarray(1.0 if size is None else size, float), (n,))[:, None, None] * CM
    v = t.v[None] * k
    V = P[:, None] + v[..., :1] * X[:, None] + v[..., 1:2] * Y[:, None] + v[..., 2:] * Zz[:, None]
    i = np.arange(n)[:, None]
    p = Part(V.reshape(-1, 3), lv=(t.lv[None] + i * m).ravel(), fs=np.concatenate([[0], (t.fs[1:][None] + i * len(t.lv)).ravel()]), uv=np.tile(t.uv * CM, (n, 1)), mi=np.tile(t.mi, n), mats=t.mats, smooth=np.tile(t.sm, n))
    if w:
        p.w = {b: np.repeat(np.asarray(x), m) for b, x in w.items()}
    if tint:
        p.at["tint"] = np.repeat(RNG(seed).normal(0, tint, n), m)[:, None] * np.ones(3)
    return p


def evenly(P, gap, closed=False):
    """points along a line, gap cm apart"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]) if closed else P, axis=0), axis=1).sum()
    return path(P, max(2 if not closed else 5, int(round(L / (gap * CM)))), closed)


def sideways(P, N, closed=False):
    """directions along and across a line of points with the normals N"""
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0))
    S = unit(np.cross(N, T))
    return unit(np.cross(S, N)), S


def lines(c, edge, side=None, gap=.8, least=1.0):
    """runs of an edge as places on the shell, longest first: [(places, closed), ...]"""
    return [(B, cl) for B, N, cl in c.edges(edge, side, n=gap * CM, base=True, least=least)]


def thread(l=.6, r=.07, mt="cotton #cfc6b0"):
    """one stitch as a small raised lozenge (cm, 8 triangles)"""
    l = l / 2
    v = [(-l, 0, -r * .5), (l, 0, -r * .5), (-l * .5, r, 0), (l * .5, r, 0), (l * .5, -r, 0), (-l * .5, -r, 0), (-l * .4, 0, r), (l * .4, 0, r)]
    return Part(v, [(0, 6, 2), (2, 6, 7, 3), (3, 7, 1), (0, 5, 6), (5, 4, 7, 6), (4, 1, 7)], mat=mt)


def stitches(o, c, B, mat="cotton #cfc6b0", length=.6, gap=.45, r=.07, lift=0.0, label=None, cross=False, closed=False):
    """a row of hand stitches along places B on the shell of c; cross: little crosses"""
    B = evenly(B, length + gap, closed)
    P, N = c.at(B, c.thick + lift * CM)
    T, S = sideways(P, N, closed)
    t = thread(length, r, mat)
    if cross:
        t = t.copy().rot("z", 45) + t.rot("z", -45)
    p = many(t, P, T, S, N, o._from(c, P), tint=.05)
    o.layer(p, label or c.label + "_stitch", None, False, grow=False)
    return p


def strands(P, D, L, r=.12, seg=4, sides=4, fall=.8, shape=None, mt="wool #cfc4a8", w=None, seed=0, wild=.10, tint=.10, taper=.6, knot=0.0, out=None):
    """hanging threads, cords or thongs: roots P, first directions D, lengths L (cm)"""
    q = RNG(seed)
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if not n:
        return Part(np.zeros((0, 3)), lv=[], fs=[0])
    D = unit(np.broadcast_to(np.asarray(D, float), (n, 3)) + q.normal(0, wild, (n, 3)))
    L = np.broadcast_to(np.asarray(L, float), (n,)) * CM
    Q = np.zeros((n, seg + 1, 3))
    Q[:, 0] = P
    for k in range(1, seg + 1):
        f = 1 - (1 - fall) ** (k / seg * 2.5)
        d = unit(D * (1 - f) + np.array([0, 0, -1.0]) * f + q.normal(0, wild * .35, (n, 3)))
        s = Q[:, k - 1] + d * (L / seg)[:, None]
        if shape is not None:
            s = shape.out(s, (r + .08) * CM)
        Q[:, k] = s
    T = unit(np.gradient(Q, axis=1))
    S = unit(np.cross(T, (0.3, 1.0, .1)))
    U = np.cross(S, T)
    a = np.arange(sides) * 2 * np.pi / sides
    R = r * CM * (1 - (1 - taper) * np.linspace(0, 1, seg + 1) ** 1.5)
    if knot:
        R = R.copy()
        R[0] *= 1 + knot
    V = Q[:, :, None] + (S[:, :, None] * np.cos(a)[None, None, :, None] + U[:, :, None] * np.sin(a)[None, None, :, None]) * R[None, :, None, None]
    j = np.arange(sides)
    i0 = (np.arange(n)[:, None, None] * (seg + 1) + np.arange(seg)[None, :, None]) * sides
    F = np.stack([i0 + j, i0 + (j + 1) % sides, i0 + (j + 1) % sides + sides, i0 + j + sides], -1).reshape(-1, 4)
    p = Part(V.reshape(-1, 3), F, mat=mt)
    if (p.normals()[:sides] * (V[0, 0] - Q[0, 0])).sum() < 0:
        p = p.flip()
    p.at["tint"] = np.repeat(q.normal(0, tint, n), (seg + 1) * sides)[:, None] * np.ones(3)
    if w:
        p.w = {b: np.repeat(np.asarray(x), (seg + 1) * sides) for b, x in w.items()}
    return p


def fringe(o, c, edge="hem", length=6, mt="wool #cfc4a8", gap=.7, r=.13, side=None, knot=.7, seed=0, mats=None, bald=0.0, wild=.08, lift=.3, keep=None, label=None):
    """twisted threads hanging from an edge of c; mats: several colours in turn; bald 0..1: missing ones; keep = fn(places) -> True where threads are"""
    out = []
    for k, (B, cl) in enumerate(lines(c, edge, side, gap)):
        if keep is not None:
            B = B[keep(B)]
        if bald and len(B):
            B = B[RNG(seed + k).random(len(B)) > bald]
        if len(B) < 2:
            continue
        P, N = c.at(B, c.thick * lift)
        W = o._from(c, P)
        L = length * RNG(seed + 9).uniform(.85, 1.08, len(B))
        ms = mats or [mt]
        for i, m in enumerate(ms):
            s = slice(i, None, len(ms))
            out.append(strands(P[s], N[s] * .15 + (0, 0, -1.0), L[s], r, 4, 4, .8, None, m, {b: x[s] for b, x in W.items()}, seed + i, wild, knot=knot))
    if out:
        p = join(out)
        o.layer(p, label or c.label + "_fringe", None, False, grow=False)
        return p


def threads(o, c, edge, n=40, length=3.0, mt=None, seed=0, side=None):
    """loose ends hanging from a torn edge"""
    for B, cl in lines(c, edge, side, .5):
        q = RNG(seed)
        B = B[np.sort(q.choice(len(B), min(n, len(B) - 1), replace=False))]
        P, N = c.at(B, c.thick * .4)
        o.layer(strands(P, N * .3 + (0, 0, -1.0), length * q.uniform(.3, 1.2, len(P)), .05, 3, 3, .7, None, mt or c.part.mats[0], o._from(c, P), seed, .35), c.label + "_threads", None, False, grow=False)


def hemline(o, c, edge="hem", width=1.3, mt=None, side=None, thick=.07, inset=.12):
    """the sewn-down fold along an edge"""
    try:
        o.trim(c, edge, mt or c.part.mats[0], width, side, inset, thick, .02, False)
    except ValueError:
        pass


def seam(o, c, B, width=.8, mt=None, thick=.06, stitch=None):
    """a felled seam along places B; stitch: material of visible stitches"""
    o.lace(c, B, mt or c.part.mats[0], width, thick, .01, c.label + "_seam")
    if stitch:
        stitches(o, c, B, stitch, lift=thick)


def ring_arm(o, c, t, side=1, a=(-180, 180), n=44):
    return o.on_arm(c, np.full(n, float(t)), np.linspace(*a, n), side)


def on_leg(o, c, t, a, side=1):
    """places on a trouser leg's shell: share t of the way, degrees a round it (0 front, 90 outer side, -90 inner side)"""
    A, B, C = o.leg_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
    s = t[..., None] * (l1 + l2)
    d = np.where(s < l1, (B - A) / l1, (C - B) / l2)
    k = np.where(s < l1, A + (B - A) / l1 * s, B + (C - B) / l2 * (s - l1))
    out_ = unit(np.cross(d, (1.0, 0, 0)))
    out_ = out_ * np.where(out_[..., 1:2] < 0, -1, 1)
    f = np.cross(out_, d)
    f = f * np.where(f[..., :1] < 0, -1, 1)
    e = f * np.cos(a)[..., None] + out_ * np.sin(a)[..., None]
    tree, m = c._tree()[0], (1, side, 1)
    Q = []
    for p, v in zip((k * m).reshape(-1, 3), (e * m).reshape(-1, 3)):
        h = tree.ray_cast(p, v, 2.2)
        Q.append(np.array(h[0]) if h[0] is not None else np.array(tree.find_nearest(p + v * .7)[0]))
    return np.array(Q).reshape(t.shape + (3,))


def leg_line(o, c, t0, t1, a=90, side=1, n=30):
    """a line down a trouser leg"""
    return on_leg(o, c, np.linspace(t0, t1, n), np.full(n, float(a)), side)


def on_cloth(o, c, y, z, back=False, limb=None, side=1):
    """places on c for a flat piece: y (cm) and z (cm up) from its middle; limb: ("arm" | "leg", share, angle)"""
    if limb is None:
        return o.front(c, y * CM, z, back)
    k, t, a = limb
    A = o.arm_axis() if k == "arm" else o.leg_axis()
    L = (np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])) / CM
    r = 6.0 if k == "arm" else 8.5
    return (o.on_arm if k == "arm" else functools.partial(on_leg, o))(c, t - z / L, a + np.degrees(y / r) * (1 if a >= 0 else -1), side)


def patch(o, c, y=0, z=8.0, w=10, h=11, mt=None, back=False, limb=None, side=1, turn=0, seed=0, stitch="cotton #2e2823", swell=.12):
    """a mended place: an uneven piece of other cloth sewn on with big stitches. Place: y (cm to the left) and height z, or limb=("leg", .5, 0) = share down the leg, angle round it"""
    q = RNG(seed)
    r, k = max(5, int(h / 1.4)), max(5, int(w / 1.4))
    v, u = np.meshgrid(np.linspace(-1, 1, r), np.linspace(-1, 1, k), indexing="ij")
    J = q.uniform(-.13, .13, (2, 2, 2))
    b = [((1 - u) * (1 - v) * J[i, 0, 0] + (1 + u) * (1 - v) * J[i, 0, 1] + (1 - u) * (1 + v) * J[i, 1, 0] + (1 + u) * (1 + v) * J[i, 1, 1]) / 4 for i in (0, 1)]
    U, V = (u * (1 + b[0]) + b[1]) * w / 2, (v * (1 + b[1]) + b[0]) * h / 2
    ca, sa = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    Y, H = U * ca - V * sa, U * sa + V * ca
    f = lambda Y, H: on_cloth(o, c, (y + Y) if limb is None else Y, (Z(z) + H * CM) if limb is None else H, back, limb, side)
    B = f(Y, H)
    p = o.panel(c, B, mt or tone(c.part.mats[0], .72), lift=.03, thick=.10, label=c.label + "_patch", swell=swell)
    s = .90
    i = np.concatenate([[(0, j) for j in range(k)], [(j, k - 1) for j in range(1, r)], [(r - 1, j) for j in range(k - 2, -1, -1)], [(j, 0) for j in range(r - 2, 0, -1)]])
    m = B.mean((0, 1))
    stitches(o, c, B[i[:, 0], i[:, 1]] * s + m * (1 - s), stitch, .9, .7, .06, .13, c.label + "_patch", closed=True)
    return p


def rolled(o, c, edge="cuff", height=4.5, mt=None, out=1.0, side=None, seed=0, label=None):
    """turned-up sleeves or trouser legs: a soft thick roll round the open end"""
    for B, N, closed in c.edges(edge, side, n=.1, base=True):
        if not closed:
            continue
        for _ in range(8):
            B = B * .5 + (np.roll(B, 1, 0) + np.roll(B, -1, 0)) * .25
        T = np.roll(B, -1, 0) - np.roll(B, 1, 0)
        I = unit(np.cross(o._shell_normals(c, B), T))
        a = np.linspace(0, 2 * np.pi, len(B), endpoint=False)
        cyc = np.stack([np.cos(a), np.sin(a)], 1)
        n1, n2, n3 = (vnoise(cyc * 1.3, .9, seed + k) - .5 for k in (1, 2, 3))
        w1, w2 = (np.sin(a * f + 5 * vnoise(cyc * .9, .8, seed + 4 + f)) * vnoise(cyc * 2, .7, seed + f) for f in (9, 14))
        P0, M = c.at(B, 0)
        J = unit(c.at(B + I * .2, 0)[0] - P0)
        g = .48 + .5 * n2                                         # where one turn lies over the other
        hh = height * (1 + .35 * n1)
        rows = []
        for x, y in ((.02, -.10), (-.05, .15), (-.05, .5), (.05, .85), (.22, 1.0), (.36, .92), ("g", .55), ("h", .98), (.76, .9), (.90, .78), (1.0, .42), (1.01, .02)):
            xx = g if x == "g" else np.minimum(g + .06, .78) if x == "h" else np.full(len(B), x)
            P, n = c.at(B + I * (np.maximum(xx, 0) * hh * CM)[:, None], 0)
            wr = (.24 * w1 * math.sin(3 * (0 if isinstance(x, str) else x) + 1) + .16 * w2) if y > .3 and isinstance(x, str) is False else (.12 * w1 if y > .3 else 0)
            rows.append(P + J * (np.minimum(xx, 0) * hh * CM)[:, None] + n * (c.thick * (y > .1) + y * out * CM * (1 + .5 * n3 + wr))[:, None])
        q = grid(np.array(rows), wrap=True, mat=mt or c.part.mats[0])
        q = q if (q.normals()[len(B) * 4:len(B) * 5] * M).sum() > 0 else q.flip()
        q.w = o._from(c, q.v)
        o.layer(q, label or c.label + "_roll", None, False, grow=False)


def strap_uv(p, width, thick=.3, shift=0.0):
    """uv of a strap made by lay(), belt(), sling() with 0 in its middle, for woven belts"""
    e = min(.35 * thick, .2 * width)
    p.uv[:, 0] -= (.55 * thick + math.hypot(e, .45 * thick) + width / 2 - e) * CM
    p.uv[:, 1] += shift * CM
    return p


# ================================================================ shirts
SLEEVE = dict(long=.955, rolled=.56, half=.44, short=.27, torn=.42, none=None)


def shirt(o, mat="white", hem="crotch", sleeve="long", open_=0.0, collar="turned", placket=True, tuck=False, rag=0.0, holes=0.0, patches=0, ease=1.0, buttons="bone", vents=True, yoke=False, seed=0, dirt=.45, label="shirt", under=False, **kw):
    """cotton shirt of peasants, riders and guerrillas. sleeve: long rolled half short torn none or a share (1 = wrist); open_: cm it stands open at the chest; collar: turned band none; tuck: worn inside the trousers (called before them, or after them when a belt or sash follows); under: for the shirt below a jacket or coat: lies close, only collar, breast and cuffs exist;
    rag: cm torn from hem and cuffs; holes 0..1; patches: number of sewn-on pieces; ease 1 = comfortable, 1.5 = very wide; yoke: gathered below a shoulder yoke"""
    m = stuff(mat, "cotton", dirt=dirt, wear=.35)
    t = SLEEVE.get(sleeve, sleeve)
    cuffs = under and t and t > .8
    if under:
        t, ease, vents, patches = None, ease * .45, False, 0
    long_ = t and t > .8
    late = tuck and any(l["cloth"] is not None and "waist" in l["cloth"].cuts for l in o.layers)
    if late:                                                    # over the trousers already worn: it bags over the belt line
        hem, kw = 7.93, {**dict(pins=("neck", "cuff", "hem")), **kw}
    zo = 10.9 - max(open_, 1) * CM
    slit = [("neck", max(.05, open_ * .24)), (zo, .05), (min(zo, 9.0), .05), (min(zo, 9.0) - .3, -1)]
    if not placket and not open_:
        slit = None
    c = make(o, "top", label, m, fabric="cotton", hem="hip" if tuck and hem == "crotch" else hem, ease=dict(chest=2.6 * ease, waist=(3.4 if not tuck else 4.2) * ease, hip=(3.4 if not tuck else 1.2) * ease), straight=.75 if not tuck else .5, sleeve=t,
             arm=(3.4 * ease, 3.6 * ease, (1.0 if long_ else 2.2) * ease), full=(1.13, 1.22, 1.14), slack=(1.02, 1.10 if long_ else 1.04), neck=(7.8, 0), front=slit, vents=[(90, 6.75, 1.5), (-90, 6.75, 1.5)] if vents and not tuck else (),
             cinch=("waist",) if tuck and not late else (), rag={**({"hem": rag} if rag and not tuck else {}), **({"cuff": rag * (1.4 if sleeve == "torn" else .5)} if rag and t else {})}, holes=holes, seed=seed, **kw)
    if collar == "turned":
        o.collar(c, 2.8, fall=5.2, point=1.6, spread=.5, thick=.16, open_=.4)
    elif collar == "band":
        o.collar(c, 2.6, thick=.2, open_=.2)
    else:
        hemline(o, c, "neck", 1.0)
    if cuffs:
        o.tight(label + "_cuffs", m, "arm", (.84, .985), thick=.2, lift=.35, fabric="cotton", cover=False)
    if t:
        for s in (1, -1):
            seam(o, c, ring_arm(o, c, .085, s, (0, 180), 30))
        if long_ and not rag:
            o.trim(c, "cuff", m, 3.4, None, 0, .16, .03)
            for s in (1, -1):
                o.buttons(c, o.on_arm(c, np.array([t - .03]), np.array([120]), s), buttons, .5, .22, "flat")
        elif sleeve in ("rolled", "half") and not rag:
            rolled(o, c, "cuff", 6.0, out=1.1, seed=seed)
        elif rag:
            threads(o, c, "cuff", 26, 3.0, seed=seed)
        else:
            hemline(o, c, "cuff")
    if placket and slit:
        z0, z1 = min(zo, 9.0) - .42, 10.55
        if open_ < 3:
            o.flat(c, -1.5, 1.5, z0, z1, m, thick=.12, lift=.03)
            stitches(o, c, o.front(c, np.full(12, 1.3 * CM), np.linspace(z0 + .05, z1, 12)), tone(m, .8), .35, .3, .04, .16)
            stitches(o, c, o.front(c, np.full(12, -1.3 * CM), np.linspace(z0 + .05, z1, 12)), tone(m, .8), .35, .3, .04, .16)
            o.row(c, 0, z1 - .08, z0 + .15, 4, buttons, .55, kind="flat", lift=.2)
        else:
            hemline(o, c, "front", 1.8)
            o.row(c, 0, zo - .12, z0 + .1, max(1, int((zo - z0) / .55)), buttons, .55, kind="flat", lift=.12)
    if yoke:
        y = np.linspace(-1.35, 1.35, 30)
        seam(o, c, o.front(c, y, np.full(30, 9.75) + .10 * np.abs(y), False)), seam(o, c, o.front(c, y, np.full(30, 9.65), True))
    if not tuck:
        if rag:
            threads(o, c, "hem", 40, 3.5, seed=seed)
        else:
            hemline(o, c, "hem", 1.2)
    q = RNG(seed + 11)
    spots = [dict(y=9, z=8.6), dict(y=-8, z=7.2), dict(limb=("arm", .5, 130), side=-1), dict(y=6, z=9.4, back=True), dict(limb=("arm", .3, 80), side=1), dict(y=-9, z=7.6, back=True)]
    for i in range(min(patches, len(spots))):
        k = spots[(i + seed) % len(spots)]
        if "limb" in k and (not t or k["limb"][1] > t - .08):
            continue
        patch(o, c, w=q.uniform(7, 11), h=q.uniform(8, 12), mt=tone(m, [.72, .85, .6][i % 3]), turn=q.uniform(-14, 14), seed=seed + i, **k)
    return c


# ================================================================ trousers
def trousers(o, mat="white", length=.93, wide=1.0, roll=0.0, rag=0.0, holes=0.0, patches=0, waist=8.15, fly=False, pockets=False, slits=None, slit_gap=5.0, points=0.0, tie=None, crotch=0.0, ease=None, full=None, fabric=None, hem=True, band=True, seed=0, dirt=.5, label="trousers", tuck=None, **kw):
    """any popular trousers. length: share of the leg (knee .5, ankle 1); wide: 1 = easy, .5 = narrow, 1.8 = baggy; roll: cm turned up; rag: cm torn from the hems; slits=(from, to): open at the outer side between these shares of the leg, slit_gap: cm they gape at the hem;
    points: cm of claw-shaped points at the hem (garrasí); tie: material of ties round the hems; crotch: cm it hangs lower; fly, pockets: sewn details of later times"""
    m = stuff(mat, "cotton", dirt=dirt, wear=.35)
    e = ease or {0: 2.4 * wide, .25: 3.2 * wide, .5: 3.4 * wide, .8: 3.4 * wide, 1: 3.2 * wide}
    L = 6.6

    def f_slit(P):
        t, a, r = o.limb_place(P, "leg")
        d = np.abs((a - 90 + 180) % 360 - 180) * np.pi / 180 * r
        g = .05 + slit_gap * .5 * CM * np.clip((t - slits[0]) / max(slits[1] - slits[0], .02), 0, 1) ** .8
        return np.where((P[:, 2] < 6.9) & ~o.is_arm(P), np.minimum(g - d, (t - slits[0]) * L), -1)

    def f_claw(P, old):
        t, a, r = o.limb_place(P, "leg")
        k = np.abs(((a + 12) / 360 * 7) % 1 - .5) * 2             # 1 between two points
        return old + points * CM * np.clip(k * 1.25 - .15, 0, 1) ** 1.3
    stiff = (fabric or m.split()[0]) in ("leather", "suede", "hide", "broadcloth", "velvet")
    c = make(o, "legs", label, m, fabric=fabric, waist=waist, length=length, ease=e, crotch=crotch, full=full or ((1.03, 1.04) if stiff else (1.10, 1.17)), slack=1.02 if stiff else 1.06, pins=("waist",), tuck=tuck,
             slits={"side": f_slit} if slits else None, cuts={"ends": f_claw} if points else None, rag={"ends": rag} if rag else None, holes=holes, seed=seed, **kw)
    if band:
        o.trim(c, "waist", m, 3.2, None, .1, .14, .03, False)
    if roll:
        rolled(o, c, "ends", roll, seed=seed, out=1.2)
    elif rag:
        threads(o, c, "ends", 26, 3.5, seed=seed)
    elif hem and not tuck:
        hemline(o, c, "ends", 1.4)
    if slits:
        hemline(o, c, "side", .9)
    for s in (1, -1):
        if not slits:
            seam(o, c, leg_line(o, c, .06, length - .03, 92, s, 40), .7)
        if tie:
            t = length - .05
            o.band("LLeg" if s > 0 else "RLeg", t, 1.0, stuff(tie, "cotton"), label=label + "_ties", thick=.18)
            P, N = c.at(on_leg(o, c, np.array([t, t + .002]), np.array([80, 100]), s), .35 * CM)
            o.layer(strands(np.repeat(P, 1, 0), N * .5 + (0, 0, -1), [7, 6], .28, 5, 4, .8, None, stuff(tie, "cotton"), o._from(c, P), seed, .2), label + "_ties", None, False, grow=False)
    if fly:
        o.flat(c, -.2, 2.6, 6.55, 7.95, m, thick=.10, lift=.03)
        stitches(o, c, o.front(c, np.interp(np.linspace(0, 1, 14), [0, .25, 1], [0, 2.3, 2.3]) * CM, np.linspace(6.6, 7.9, 14)), tone(m, 1.4), .3, .25, .035, .12)
        o.buttons(c, o.front(c, [.9 * CM], [8.0]), "horn", .75, .2, "flat")
    if pockets:
        for s in (1, -1):
            B = o.front(c, s * np.linspace(5.0, 11.0, 14) * CM, np.linspace(7.9, 7.05, 14))
            seam(o, c, B, .9)
            stitches(o, c, B, tone(m, 1.4), .3, .25, .035, .1)
        o.pocket(c, 8, 7.35, 11, 12, 0, back=True, swell=.3), o.pocket(c, -8, 7.35, 11, 12, 0, back=True, swell=.3)
    q = RNG(seed + 5)
    spots = [("leg", .47, 8, 1), ("leg", .30, -20, -1), ("leg", .52, 15, -1), ("leg", .22, 160, 1), ("leg", .68, 100, 1), ("leg", .40, 60, 1)]
    for i in range(min(patches, 6)):
        k, t, a, s = spots[(i + seed) % 6]
        if t < length - .1:
            patch(o, c, limb=(k, t, a), side=s, w=q.uniform(8, 12), h=q.uniform(9, 14), mt=tone(m, [.7, .85, .58][i % 3]), turn=q.uniform(-12, 12), seed=seed + i)
    return c


def calzon(o, mat="white", length=.93, wide=1.15, **kw):
    """white cotton calzón of Mexican and Andean peasants: wide, straight, folded over at the waist"""
    return trousers(o, mat, length, wide, **{**dict(label="calzon"), **kw})


def drawers(o, mat="white", length=.80, wide=1.25, lace=8.0, **kw):
    """white under-trousers with an openwork edge (calzoncillos cribados, ceroulas); lace: cm, 0 = plain"""
    c = trousers(o, mat, length, wide, **{**dict(label="drawers", hem=not lace), **kw})
    if lace:
        flounce(o, c, "ends", lace, lacework())
    return c


def flounce(o, c, edge, width=8, mt="cotton #ddd6c4", waves=11, depth=.8, seed=0, flare=.5, label=None):
    """a gathered strip (lace, frill) hanging from an edge"""
    for B, cl in lines(c, edge, None, .5):
        P, N = c.at(B, c.thick * .3)
        n = len(P)
        T, S = sideways(P, N, cl)
        O = unit(N * (1, 1, .2))
        a = np.arange(n) / n * 2 * np.pi * waves + 1.5 * vnoise(np.arange(n)[:, None] * .08, 1, seed)
        rows = [P + O * (.02) + np.array([0, 0, .06])]
        for x in np.linspace(0, 1, 7)[0:]:
            rows.append(P + O * ((flare * x + depth * x ** .7 * np.sin(a)) * CM)[:, None] + T * (depth * .5 * x * np.cos(a) * CM)[:, None] - np.array([0, 0, 1.0]) * width * x * CM)
        u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=1))])
        V = np.array([.06] + [-width * x * CM for x in np.linspace(0, 1, 7)])
        uv = np.stack(np.meshgrid(u if cl else u[:-1], V), -1)
        g = grid(np.array(rows), wrap=cl, mat=mt, uv=uv)
        g = g if (g.normals()[n:2 * n] * O).sum() > 0 else g.flip()
        g.w = o._from(c, np.tile(P, (len(rows), 1)))
        o.layer(g, label or c.label + "_lace", None, False, grow=False)


def lacework(w=8.0, dirt=.2):
    """material text: white openwork (crivo) with a scalloped edge, 0 at its upper edge"""
    name = "latin lacework %g %g" % (w, dirt)
    if name in mat.DEFINED:
        return name
    px = 24
    W, H = int(8 * px), int(w * px)
    x, y = np.meshgrid((np.arange(W) + .5) / px, (np.arange(H) + .5) / px)
    d = w - y                                                    # from the upper edge
    a = np.ones((H, W))
    g = (np.mod(x, .5) > .13) & (np.mod(y, .5) > .13)            # drawn threads
    r = np.hypot(np.mod(x, 4) - 2, y - w * .52)
    s = np.abs(np.mod(x, 4) - 2) + np.abs(y - w * .52)
    net = (d > w * .16) & (d < w * .84)
    a[net & g] = 0
    a[net & (r < 1.5) & (r > .55)] = 1
    a[net & (s < 2.6) & (s > 2.1)] = 1
    a[(np.hypot(np.mod(x, 2) - 1, y - .95) > 1.0) & (y < .95)] = 0
    a[(np.hypot(np.mod(x, 2) - 1, y - .95) < .32)] = 0
    f = os.path.join(ART, "wl_lacework_%g.png" % w)
    png(f, np.dstack([np.ones((H, W, 3)) * col("white") * (1 - .06 * np.mod(np.floor(x / .25) + np.floor(y / .25), 2))[..., None], a]))

    def fn(nm):
        n = mat.Net(nm)
        uv = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.uv((1 / (8 * CM), 1 / (w * CM))), i1=(0, 1, 0))
        t = n.t.nodes.new("ShaderNodeTexImage")
        t.image, t.extension = bpy.data.images.load(f, check_existing=True), "REPEAT"
        n.t.links.new(uv, t.inputs[0])
        return n.finish(mat.grime(n, t.outputs[0], dirt), .85, 0, n.bump(n.noise(60, 3), .2, .01), Alpha=t.outputs[1])
    return define(name, fn)


def slit_trousers(o, mat="velvet #1d1a1c", under="white", open_at=.36, length=.92, gap=7.0, wide=.62, under_length=None, buttons="silver", button_gap=4.2, trim=None, lace=0.0, fabric=None, label="calzonera", under_wide=1.05, seed=0, **kw):
    """trousers open at the outer side over white drawers: Mexican calzonera (default), Andean knee breeches (length=.53, open_at=.33, under_length=.68), Llanos riders. open_at: share of the leg from where they gape, gap: cm at the hem;
    buttons: a row of them down both edges of the seam (None: none); trim: braid along the slit. Returns (trousers, drawers)"""
    u = drawers(o, under, under_length or length - .06, under_wide, lace, label="drawers", seed=seed)
    c = trousers(o, mat, length, wide, slits=(open_at, length), slit_gap=gap, fabric=fabric, label=label, seed=seed, **kw)
    if trim:
        o.trim(c, "side", stuff(trim, "wool"), 1.4, None, .4, .14, .05, False)
    if buttons:
        for s in (1, -1):
            for B, cl in lines(c, "side", s, .4, .3):
                f = B[:, 0] > np.median(B[:, 0]) if np.ptp(B[:, 2]) < .5 else np.concatenate([[True], np.diff(np.argsort(np.argsort(-B[:, 2]))) >= 0])
                i = int(np.argmax(B[:, 2]))
                for run in (B[:i][::-1], B[i:]):
                    if len(run) > 3 and run[:, 0].mean() > B[:, 0].mean() - 1e-6 or len(run) > 3 and button_gap < 3:
                        L = np.linalg.norm(np.diff(run, axis=0), axis=1).sum() / CM
                        Q = path(run, max(2, int(L / button_gap)))
                        Q = Q + np.array([.09, 0, 0])
                        o.buttons(c, Q, buttons, .85, .12, "dome")
            B = leg_line(o, c, .08, open_at - .02, 84, s, max(2, int((open_at - .1) * 6.6 / CM / button_gap)))
            o.buttons(c, B, buttons, .85, .12, "dome")
    return c, u


def bombacha(o, mat="cotton #8a7a5c", length=.93, wide=2.3, pleats=True, tuck=None, seed=0, **kw):
    """gaúcho's bombacha: very wide trousers narrowed and buttoned above the ankle, with smocking (favos) down the sides"""
    e = {0: 3.0, .15: 2.2 * wide, .4: 3.6 * wide, .7: 3.6 * wide, length - .05: 1.6 * wide, length: 1.0}
    c = trousers(o, mat, length, wide, ease=e, crotch=5, full=(1.14, 1.24), label="bombacha", hem=False, seed=seed, tuck=tuck, **kw)
    if not tuck:
        o.trim(c, "ends", c.part.mats[0], 3.0, None, 0, .16, .03)
    if pleats:                                                   # honeycomb smocking: crossing rows of little stitches
        for s in (1, -1):
            for k in (-1, 1):
                t = np.linspace(.10, min(length, .85), 60)
                a = 92 + k * 7 * np.abs((t * 26) % 2 - 1) + k * 3
                stitches(o, c, on_leg(o, c, t, a, s), tone(c.part.mats[0], .55), .8, .25, .09, .05)
    return c


# ================================================================ ponchos, blankets, cloaks
def poncho(o, mat=None, hem="hip", arm=.52, ease=2.0, neck=8.4, slit=11.0, drop=24, corner=0.0, fringe_=0.0, fringe_mats=None, binding=None, collar=0.0, open_front=False, full=(1.07, 1.22), fabric="wool", rag=0.0, holes=0.0, patches=0, seed=0, label="poncho", **kw):
    """poncho of any country over both arms. mat: any material text (default woven("andes")); hem: height of its front and back edge, arm: share of the arms it covers (.3 keeps them free for a rifle, .8 = a rider's wide one), corner: cm the middle hangs lower;
    slit: cm of the opening below the neck; open_front: open all the way down (ruana); fringe_: cm; binding: ribbon round the edges; collar: cm of a standing collar"""
    m = stuff(mat or woven("andes"), "wool", dirt=.35, wear=.3)
    zh = Z(hem)

    def f_slit(P):
        if open_front:
            g = np.interp(P[:, 2], [zh, 9.0, 10.7], [.24, .12, .16])
            return np.where(P[:, 0] > .15, g - np.abs(P[:, 1]), -1)
        zb = 10.6 - slit * CM
        g = .04 + .11 * np.clip((P[:, 2] - zb) / max(slit * CM, .1), 0, 1)
        return np.where(P[:, 0] > .15, np.minimum(g - np.abs(P[:, 1]), P[:, 2] - zb), -1)
    c = make(o, "poncho", label, m, hem=hem, arm=arm, ease=ease, full=full, neck=neck, slit=0, drop=drop, corner=corner, fabric=fabric, slits={"front": f_slit} if slit or open_front else None, flat=flat_poncho,
             rag={"hem": rag} if rag else None, holes=holes, seed=seed, **kw)
    if binding:
        b = stuff(binding, "wool", dirt=.3)
        for e in ("neck", "front") + (("hem", "cuff") if not fringe_ else ()):
            o.trim(c, e, b, 1.5, None, 0, .14, .04)
    else:
        for e in ("neck", "front", "hem"):
            hemline(o, c, e, 1.1)
    if collar:
        o.collar(c, collar, mat=binding and stuff(binding, "wool"), spread=.4, lean=.02)
    if fringe_:
        fm = fringe_mats or ["wool #c8bda2 dirt=.3"]
        fringe(o, c, "hem", fringe_, mats=[stuff(x, "wool", dirt=.3) for x in fm], gap=.62, seed=seed, wild=.05)
    if rag:
        threads(o, c, "hem", 90, 4, "wool #8a7a62", seed=seed)
    q = RNG(seed + 3)
    for i, (y, z, b) in enumerate([(11, 8.1, False), (-13, 9.0, False), (6, 8.4, True), (-10, 7.7, True)][:patches]):
        patch(o, c, y, z, q.uniform(9, 14), q.uniform(9, 13), ["wool #6a5a44", "wool #4a4238", "wool #7d6a50"][i % 3], b, turn=q.uniform(-15, 15), seed=seed + i, stitch="wool #cfc4a8")
    return c


def ruana(o, mat=None, hem="seat", arm=.60, **kw):
    """ruana of the Colombian and Venezuelan mountains: thick square blanket, open in front from top to bottom"""
    return poncho(o, mat or woven("ruana"), hem, arm, **{**dict(open_front=True, slit=0, binding="black", label="ruana", drop=30, full=(1.05, 1.15)), **kw})


def over_shoulder(o, mat=None, side=1, width=34.0, inner=3.6, front=6.0, back=5.5, layers=2, fringe_=6.0, fringe_mats=None, fabric="wool", seed=0, label="blanket", ease=2.4, **kw):
    """a folded sarape, ruana or blanket hanging over one shoulder (1 = left), in front to the height front and behind to back. inner: cm from the middle where it begins; layers: visible folded edges"""
    m = stuff(mat or woven("jorongo"), "wool", dirt=.35, wear=.3)
    y0, y1, zf, zb = inner * CM, (inner + width) * CM, Z(front), Z(back)
    f_side = lambda P, old: np.maximum(y0 + .25 * np.clip(9.2 - P[:, 2], 0, 3) * .35 - P[:, 1] * side, P[:, 1] * side - y1)
    f_hem = lambda P, old: np.where(P[:, 0] > .1, zf, zb) - P[:, 2] + .10 * np.sin(P[:, 1] * 2.2 + seed)

    def flat(o_, c):
        B = c.part.at["base"]
        zr, xr = ridge(o, np.abs(B[:, 1]))
        dx, dz = B[:, 0] - xr, np.maximum(zr - B[:, 2], 0)
        w = SIZES.get(m, (60, 200))[0]
        c.part.uv = np.stack([(np.abs(B[:, 1]) - (y0 + y1) / 2) + (w / 4 if layers > 1 else 0) * CM * .6, np.sign(dx) * np.hypot(dx, dz)], 1)[c.part.lv]
    c = make(o, "top", label, m, fabric=fabric, thick=.85, hem=min(zf, zb), sleeve=None, armhole=11, ease=dict(chest=ease, waist=ease + .8, hip=ease + 1.2), straight=.9, neck=(8.6, 0), full=(1.10, 1.0, 1.22), pins=("ridge",), cuts={"side": f_side, "hem": f_hem, "neck": lambda P, old: old,
             "ridge": lambda P, old: np.where(P[:, 2] > 9.6, -np.abs(P[:, 0] - .02), -1)}, flat=flat, trunk_only=True, seed=seed, **kw)
    for e in ("side", "hem"):
        hemline(o, c, e, 1.2)
    if layers > 1:                                               # the folded edge: a second layer peeps out
        try:
            o.trim(c, "side", m, .9, None, -.45, .30, -.25, False)
        except ValueError:
            pass
    if fringe_:
        fringe(o, c, "hem", fringe_, mats=[stuff(x, "wool", dirt=.3) for x in (fringe_mats or ["cream"])], gap=.6, seed=seed)
    return c


def blanket_roll(o, mat=None, side=1, r=5.4, low=6.9, ties="leather #3a261a", label="blanket", seed=0):
    """rolled sarape or poncho worn from one shoulder (1 = left) to the other hip, tied near its ends"""
    s, m = side, stuff(mat or woven("jorongo"), "wool", dirt=.35)
    P = [(.5, 1.35 * s, 10.55), (1.1, .75 * s, 9.6), (1.28, .05 * s, 8.75), (1.02, -.85 * s, 7.75), (.35, -1.32 * s, low + .1), (-.42, -1.18 * s, low + .45), (-.86, -.3 * s, 8.6), (-.72, .7 * s, 9.9), (-.10, 1.36 * s, 10.75)]
    g = o.bundle(P, m, r, folds=5, closed=True, label=label, seed=seed, flat=.86)
    if ties:
        for a in (P[4], P[5]):
            a = np.array(a)
            o.cord([a + (0, 0, .55), a + (.30 if a[0] > 0 else -.3, -.12 * s, .1), a + (.05, -.1 * s, -.45)], .35, ties, False, lift=.2, label=label)
    return g


def cloak(o, mat="wool #7a3a24", hem="calf", side=100, front=40, how="knot", at=0.0, flare=12, pattern=None, fringe_=0.0, border=None, seed=0, label="cloak", **kw):
    """rectangular cloak hanging behind from the shoulders: Inca yacolla, Mexican tilma, chief's cloak. how: knot (its corners tied; at = angle of the knot, 0 breast, -60 right shoulder), pin, open; border: ribbon along the edges"""
    m = stuff(mat, "wool", dirt=.3, wear=.3)
    kw.setdefault("full", (1.10, 1.55))
    c = make(o, "cape", label, m, hem=hem, side=side, front=front, flare=flare, flat=lambda o_, c_: flat_tube(o, c_, hem, SIZES.get(m, (0, 0))[1], 180, 8.0, False), seed=seed, **kw)
    if border:
        for e in ("front", "hem"):
            o.trim(c, e, stuff(border, "wool"), 2.6, None, .1, .12, .03, False)
    else:
        hemline(o, c, "front"), hemline(o, c, "hem")
    if fringe_:
        fringe(o, c, "hem", fringe_, stuff(border or "cream", "wool"), seed=seed)
    if how == "knot":
        z = 10.15 if abs(at) < 30 else 10.45
        q, N = o.spot(at, z)
        for s in (1, -1):                                        # the two corners run to the knot
            e = [B for B, cl in lines(c, "front", s, .8)]
            if e:
                B = e[0][np.argsort(-e[0][:, 2])][:1]
                P, n = c.at(B, .3 * CM)
                mid = (P[0] + q) / 2 + N * .16 + (0, 0, .05)
                L = [P[0], mid, q + N * .12]
                o.layer(o.weights(_rope(L, 2.0, m, seed + s), smooth=2), label, None, False, grow=False)
        o.knot(at, z, 5.5, m, label=label)
        for k, s in enumerate((1, -1)):
            o.hang(at + s * 5, z - .12, 11, 5, m, 2, .5, 1.3, sway=s * 2.5, label=label, seed=seed + k)
    elif how == "pin":
        silver_pin(o, at, 10.05)
    return c


def _rope(P, r, mt, seed=0, m=10):
    """a gathered end of cloth as a soft tapering strand (free part, cm radius)"""
    Q = path(P, 14)
    a = np.linspace(0, 2 * np.pi, m * 2, endpoint=False)
    T, S, N = frames(Q)
    t = np.linspace(0, 1, len(Q))
    R = r * CM * (1.25 - .55 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** .5)[:, None] * (1 + .16 * np.sin(a[None] * 5 + 2 * t[:, None] + seed))
    V = Q[:, None] + S[:, None] * (R * np.cos(a))[..., None] + N[:, None] * (R * .7 * np.sin(a))[..., None]
    g = grid(V, wrap=True, mat=mt, caps=True)
    return g if (g.normals()[:2 * m] * (V[0] - Q[0])).sum() > 0 else g.flip()


# ================================================================ sashes and belts
def sash(o, mat="red", height=9.5, z="waist", knot=68, ends=(36, 28), width=8.0, fringe_=5.0, folds=6, tilt=.8, depth=.7, seed=0, label="sash", fringe_mat=None):
    """cloth wound round the waist (faja, ceñidor), tied at the angle knot (None: ends tucked in), ends: lengths of the hanging ends in cm"""
    m = stuff(mat, "wool", dirt=.35, wear=.3)
    g = o.sash(z, height, m, folds=folds, depth=depth, tilt=tilt, seed=seed, label=label)
    if knot is not None:
        o.knot(knot, Z(z) - .05, 5.2, m, label=label)
        for i, l in enumerate(ends):
            o.hang(knot + (i * 2 - 1) * 5, Z(z) - .18, l, width, m, 2, .6, 1.25, fringe_, fringe_mat and stuff(fringe_mat, "wool"), sway=(i * 2 - 1) * 2.0, label=label, seed=seed + i)
    return g


def woven_belt(o, pattern=None, z="waist", width=6.5, turns=1, knot=None, ends=(24,), tassels="red", tilt=.4, thick=.35, seed=0, label="belt"):
    """figured woven belt: chumpi of the Andes (default), trariwe of the Mapuche; pattern: a material text whose width is that of the belt: woven("chumpi", motif="llama"); knot: angle where it is tied, with hanging ends"""
    m = pattern or woven("chumpi", w=width)
    for k in range(turns):
        p, P, N = o.belt(Z(z) + (k - (turns - 1) / 2) * width * .8 * CM, width, m, tilt + k * .6, label=label, thick=thick, edge=.2)
        strap_uv(p, width, thick, seed * 9.7 + k * 13)
    if knot is not None:
        o.knot(knot, z, width * .62, m, label=label)
        for i, l in enumerate(ends):
            q = o.hang(knot + (i * 2 - 1) * 4 * (len(ends) > 1), Z(z) - .15, l, width * .85, m, 1, .15, 1.0, sway=(i * 2 - 1) * 1.5, label=label, seed=seed + i, wave=.5)
            q.uv[:, 0] -= width * .425 * CM
            if tassels:
                a = math.radians(knot)
                e = q.v[q.v[:, 2] < q.v[:, 2].min() + .03]
                P = np.linspace(e[np.argmin(e @ (-math.sin(a), math.cos(a), 0))], e[np.argmax(e @ (-math.sin(a), math.cos(a), 0))], 5)
                o.layer(o.weights(strands(np.repeat(P, 9, 0) + RNG(seed).normal(0, .012, (45, 3)), (0, 0, -1), 6.5, .16, 4, 4, .9, None, stuff(tassels, "wool"), None, seed, .16), smooth=0), label, None, False, grow=False)
    return p, P, N


def along(P, N, gap, start=0.0, end=1.0, closed=True, skip=None):
    """places gap cm apart on a strap: points, outward normals, directions along it, across it (pointing up)"""
    P, N = np.asarray(P), np.asarray(N)
    Q = np.concatenate([P, P[:1]]) if closed else P
    M = np.concatenate([N, N[:1]]) if closed else N
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    at = np.arange(start * s[-1], end * s[-1] - gap * CM * .5, gap * CM)
    q, n = (np.stack([np.interp(at, s, A[:, k]) for k in range(3)], 1) for A in (Q, M))
    e = 1e-2
    t = unit(np.stack([np.interp(at + e, s, Q[:, k]) - np.interp(at - e, s, Q[:, k]) for k in range(3)], 1))
    n = unit(n - t * (n * t).sum(1, keepdims=True))
    a = np.cross(n, t)
    a = a * np.where(a[:, 2:] < 0, -1, 1)
    m = np.ones(len(q), bool) if skip is None else ~skip(q)
    return q[m], n[m], np.cross(a, n)[m], a[m]


def cartridge(case=5.6, bullet=2.6, r=.6, mt="brass #b98f45 wear=.4", tip="copper", seg=6):
    """one rifle cartridge lying against its belt, bullet down, back on x = 0 (cm)"""
    b = -case * .52
    p = lathe([(0, -b + .06), (r, -b + .02), (r * .97, -b - .34), (r * .9, b + .9), (r * .62, b + .3)][::-1], seg, mt)
    q = lathe([(0, b - bullet), (r * .46, b - bullet * .55), (r * .57, b + .3)], seg, tip)
    return (p + q).move(r + .12, 0, 0)


def loops(o, P, N, gap, mt, r=.6, width=2.8, item=None, seed=0, missing=.05, start=0.0, end=1.0, closed=True, skip=None, label="cartridges", lift=0.0, grow=True):
    """a row of loops with cartridges on a strap (P, N from belt() or sling()). item: the part in each loop (None: empty loops)"""
    q, n, t, a = along(P, N, gap, start, end, closed, skip)
    g = r + .14
    A = np.linspace(-.25, np.pi + .25, 6)
    prof = np.concatenate([[(0, -gap * .5)], np.stack([g * .15 + g * 1.0 * np.sin(A) + g * .75, -g * 1.06 * np.cos(A)], 1), [(0, gap * .5)]])
    prof[:, 0] = np.maximum(prof[:, 0], .02)
    w = width / 2
    L = np.array([[(x * k + .0, y, z) for x, y in prof] for z, k in ((-w, .9), (w, .9))])
    lp = grid(L, mat=mt)
    lp = lp if (lp.normals()[:, 0]).sum() > 0 else lp.flip()
    W = o.weights(Part(q, lv=[], fs=[0]), smooth=0).w if len(q) else {}
    full = RNG(seed).random(len(q)) >= missing
    out = [many(lp, q, n, t, a, W)]
    if item is not None and full.any():
        z = RNG(seed + 1).normal(0, .14, full.sum())
        out.append(many(item, q[full] + a[full] * z[:, None] * CM, n[full], t[full], a[full], {b: x[full] for b, x in W.items()}, tint=.05, seed=seed))
    p = join(out)
    top = False
    if grow:                                                     # what is worn over it lies on the cartridges
        h = (2 * r + .1) * CM
        s = 2.3 * CM
        top = grid(np.stack([P - np.cross(N, unit(np.gradient(P, axis=0))) * x * s + N * h * (1 if x == 0 else .8) for x in (-1, 0, 1)], 1), wrap_rows=closed)
        top = top if (top.normals() * np.repeat(N, 3, 0)).sum() > 0 else top.flip()
        top.w = o.weights(top, smooth=0).w
    o.layer(p, label, None, False, grow=top)
    return p


def cartridge_belts(o, cross=2, waist=True, mat="leather #4b3020 wear=.5", width=6.4, item=None, gap=1.62, missing=.06, low=7.15, waist_z="waist", over=.98, buckle="brass", seed=0, r=.6, label="cartridges"):
    """crossed cartridge belts of the Mexican revolution. cross: 2 both shoulders, 1 only the left, -1 only the right, 0 none; waist: also round the waist; item: another part for the loops (cartridge(case, bullet, r))"""
    it = item or cartridge(r=r)
    tail = lambda q: (q[:, 2] > 10.45)                           # nothing on top of the shoulders
    for k, s in enumerate({2: (-1, 1), 1: (1,), -1: (-1,), 0: ()}[cross]):
        p, P, N = o.sling(s, -s * 88, low, width, mat, over=over, label="cartridge_belts", thick=.35)
        loops(o, P, N, gap, tone(mat, 1.12), r, item=it, seed=seed + k, missing=missing, skip=tail, label=label)
    if waist:
        p, P, N = o.belt(waist_z, width, mat, 1.2, label="cartridge_belts", thick=.35)
        loops(o, P, N, gap, tone(mat, 1.12), r, item=it, seed=seed + 7, missing=missing, skip=lambda q: (np.abs(q[:, 1]) < .40) & (q[:, 0] > .2), label=label)
        frame_buckle(o, 0, Z(waist_z) - .05, 5.6, 6.8, buckle)
    return p, P, N


def frame_buckle(o, angle, z, w=5.0, h=5.5, mt="brass", tongue=True, lift=.55, plate=False, label="buckles"):
    """belt buckle, w x h cm: an open frame with a tongue, or a plate"""
    t = .32
    if plate:
        q = globals()["plate"]([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], .25, mt, bevel=.07, plane="yz").move(.1, 0, 0)
    else:
        c = [(0, -w / 2, -h / 2), (0, w / 2, -h / 2), (0, w / 2, h / 2), (0, -w / 2, h / 2)]
        P = path([np.array(c[i]) * (1, .97, .97) + (np.array(c[(i + 1) % 4]) - np.array(c[i])) * f for i in range(4) for f in (.06, .5, .94)], 40, True)
        q = tube(P, t, 6, mt, closed=True)
        if tongue:
            q = q + tube([(0, w * .5, 0), (.45, 0, 0), (.3, -w * .52, 0)], [.2, .22, .14], 6, mt)
    return o.put(q.scale(CM), angle, z, lift=lift, label=label)


def silver_pin(o, angle=0, z=10.0, r=3.2, mt="silver", label="silver"):
    """tupu: disc-headed pin of Andean and Mapuche women, also used for cloaks"""
    q = lathe([(0, .35), (r * .55, .30), (r * .6, .42), (r * .66, .30), (r * .93, .22), (r, .10), (r * .96, 0)][::-1], 28, mt).rot("y", 90) + tube([(.25, 0, 0), (.35, r * .8, -r * 1.6), (.15, r * 1.5, -r * 3.0)], [.22, .2, .05], 6, mt)
    return o.put(q.scale(CM), angle, z, lift=.5, label=label)


# ================================================================ needlework, braid, lacing, ornaments
def braid_on(o, c, B, mt="silver", r=.2, lift=0.0, closed=False, gap=.9, sides=4, label=None):
    """a thin round braid or cord sewn on c along places B (r in cm)"""
    B = evenly(B, gap, closed)
    if len(B) < 2:
        return
    P, N = c.at(B, c.thick + (lift + r * .55) * CM)
    p = tube(P, r * CM, sides, stuff(mt, "silk"), closed=closed)
    p.w = o._from(c, p.v)
    o.layer(p, label or c.label + "_braid", None, False, grow=False)
    return p


def along_edge(o, c, edge="front", side=None, which=0):
    """-> (fn, length): fn(u, v) gives places on c, u cm along an edge (front edges begin at the upper end), v cm inwards from it. For rows of buttons, braid and stitches that follow an edge"""
    B, N, cl = c.edges(edge, side, n=.06, base=True)[which]
    B = np.array(B)
    for _ in range(8):
        B[1:-1] = B[1:-1] * .5 + (B[:-2] + B[2:]) * .25
    T = unit(np.roll(B, -1, 0) - np.roll(B, 1, 0) if cl else np.gradient(B, axis=0))
    I = unit(np.cross(o._shell_normals(c, B), T))
    for _ in range(6):
        I[1:-1] = I[1:-1] * .5 + (I[:-2] + I[2:]) * .25
    if not cl and B[0, 2] < B[-1, 2]:
        B, I = B[::-1], I[::-1]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]) / CM

    def fn(u, v=0.0):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        at = lambda A: np.stack([np.interp(u, s, A[:, k]) for k in range(3)], -1)
        return at(B) + at(I) * v[..., None] * CM
    return fn, s[-1]


def border(o, c, edge="front", kind="wave", mt="silver", r=.16, inset=1.2, width=2.0, step_=2.6, side=None, start=1.0, end=1.0, label=None):
    """braid that runs along an edge. kind: line, double, wave, loops, greca (square meander), zigzag, stitch (sewing thread), stitch2 (two rows)"""
    for s in ((1, -1) if side is None and edge in ("front", "side", "cuff", "ends") else (side,)):
        try:
            fn, L = along_edge(o, c, edge, s)
        except IndexError:
            continue
        u = np.arange(start, L - end, .25)
        if len(u) < 4:
            continue
        t = u / step_
        if kind in ("line", "double"):
            for k in range(1 + (kind == "double")):
                braid_on(o, c, fn(u, inset + k * width), mt, r, label=label)
        elif kind.startswith("stitch"):
            for k in range(2 if kind.endswith("2") else 1):
                stitches(o, c, fn(u, inset + k * width), stuff(mt, "cotton"), .6, .4, r, .02, label)
        else:
            f = np.mod(t, 1)
            x, y = {"wave": (u, .5 - .5 * np.cos(2 * np.pi * t)), "loops": (u - .32 * step_ * np.sin(2 * np.pi * t), .5 - .5 * np.cos(2 * np.pi * t)), "greca": (u, np.clip(np.sin(2 * np.pi * t) * 6 + .5, 0, 1)), "zigzag": (u, np.abs(f * 2 - 1))}[kind]
            braid_on(o, c, fn(x, inset + y * width), mt, r, gap=.45 if kind in ("greca", "loops") else .6, label=label)


def _spiral(x, y, r, a=0.0, turns=1.4, hand=1, n=22):
    t = np.linspace(0, 1, n)
    q, R = math.radians(a) + hand * 2 * np.pi * turns * t, r * (1 - .86 * t ** .85)
    return np.stack([x + R * np.cos(q), y + R * np.sin(q)], 1)


def _leaf(x, y, a, l=2.4, w=1.0, n=15):
    t = np.linspace(0, 2 * np.pi, n)
    p, a = np.stack([l / 2 - l / 2 * np.cos(t), w / 2 * np.sin(t)], 1), math.radians(a)
    return p @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + (x, y)


def _motifs():
    M, flip = {}, lambda L: L + [q * (-1, 1) for q in L]
    M["scroll"] = [np.array([(0, -5), (.12, -3), (-.1, 0), (.08, 2.4), (0, 3.4)])] + flip([np.concatenate([[(.05, y - 1.9 * k), (.9 * k, y - 1.7 * k)], _spiral(2.5 * k, y, 1.5 * k, -90, 1.3)]) for y, k in ((-2.6, 1.1), (.4, 1.0), (2.8, .8))] + [_leaf(.2, 3.3, 50, 1.9, .8), _leaf(.9, -4.4, -12, 2.6, .9)]) + [_leaf(0, 3.3, 90, 2.2, .9)]
    t = np.linspace(0, 2 * np.pi, 61)
    M["flower"] = [np.stack([(1.0 + 1.5 * np.abs(np.cos(3 * t))) * np.cos(t), (1.0 + 1.5 * np.abs(np.cos(3 * t))) * np.sin(t)], 1), np.stack([.6 * np.cos(t[::5]), .6 * np.sin(t[::5])], 1)] + flip([np.concatenate([[(1.6, -2.3 * h), (2.3, -2.9 * h)], _spiral(3.6, -2.4 * h, 1.2, -100 * h, 1.2, h)]) for h in (1, -1)] + [_leaf(2.6, 0, 0, 2.6, 1.0)]) + [_leaf(0, 2.6, 90, 2.4, 1.0), _leaf(0, -2.6, -90, 2.4, 1.0)]
    M["spray"] = [np.array([(0, -5), (.4, -2), (-.2, 1), (.3, 4)])] + [_leaf(.3 * math.sin(y), y, 90 + s * 52, 2.4 - .12 * (y + 5), .85) for y in np.arange(-4.4, 3.8, 1.5) for s in (1, -1)] + [_leaf(.3, 3.9, 86, 2.0, .9)]
    M["horseshoe"] = [np.stack([k * np.sin(a_), -k * np.cos(a_) * 1.1], 1) for k in (3.4, 2.2) for a_ in (np.linspace(np.pi * .16, np.pi * 1.84, 30),)] + [np.array([(3.4 * math.sin(a), -3.4 * 1.1 * math.cos(a)), (2.2 * math.sin(a), -2.2 * 1.1 * math.cos(a))]) for a in (np.pi * .16, np.pi * 1.84)]
    M["star"] = [np.stack([(R * np.where(np.arange(17) % 2 == 0, 1, .42)) * np.sin(np.arange(17) * np.pi / 8), (R * np.where(np.arange(17) % 2 == 0, 1, .42)) * np.cos(np.arange(17) * np.pi / 8)], 1) for R in (4.6, 3.0)]
    M["cross"] = [np.array([(-.8, -4.5), (.8, -4.5), (.8, .8), (3.2, .8), (3.2, 2.2), (.8, 2.2), (.8, 4.5), (-.8, 4.5), (-.8, 2.2), (-3.2, 2.2), (-3.2, .8), (-.8, .8), (-.8, -4.5)], float)]
    return M


SEW = _motifs()


def embroider(o, c, motif="scroll", y=0.0, z=9.0, size=12, mt="silver", r=.15, back=False, limb=None, side=1, turn=0.0, gap=.7, label=None):
    """a sewn ornament of thin braid on garment c: scroll, flower, spray, horseshoe, star, cross. Middle at y (cm to his left) and height z, or limb=("arm", .22, 90) / ("leg", .5, 90) (share, angle); size: height in cm"""
    a = math.radians(turn)
    for q in SEW[motif]:
        q = q * size / 10
        straight = motif in ("star", "cross") or len(q) < 3
        Q = q if straight else path(q, max(4, int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / gap)))
        if straight:
            Q = np.concatenate([q[i] + (q[i + 1] - q[i]) * np.linspace(0, 1, max(2, int(np.linalg.norm(q[i + 1] - q[i]) / gap)), endpoint=False)[:, None] for i in range(len(q) - 1)] + [q[-1:]])
        U, V = Q[:, 0] * math.cos(a) - Q[:, 1] * math.sin(a), Q[:, 0] * math.sin(a) + Q[:, 1] * math.cos(a)
        B = on_cloth(o, c, (y + U) if limb is None else U, (Z(z) + V * CM) if limb is None else V, back, limb, side)
        P, N = c.at(B, c.thick + r * .55 * CM)
        p = tube(P, r * CM, 4, stuff(mt, "silk"))
        p.w = o._from(c, p.v)
        o.layer(p, label or c.label + "_braid", None, False, grow=False)


def lay_on(o, part, y=0.0, z=9.5, back=False, lift=.12, stiff=1, label="silver", grow=False):
    """fits a flat ornament to the chest or back over everything worn. part in cm: x = height above the cloth, y = to his left, z = up, origin at the place (y cm to his left, height z). stiff: how little it follows hollows"""
    s, q, zz = (-1 if back else 1), part.copy(), Z(z)
    lo, hi = q.v.min(0), q.v.max(0)
    ys, zs = (np.linspace(lo[k] - 1, hi[k] + 1, max(4, int((hi[k] - lo[k]) / 1.2) + 3)) for k in (1, 2))
    R = np.full((len(zs), len(ys)), np.nan)
    for i, h in enumerate(zs):
        for j, a in enumerate(ys):
            t = o.core.tree.ray_cast((5 * s, (y + a * s) * CM, zz + h * CM), (-s, 0, 0), 5.5)
            if t[0] is not None:
                R[i, j] = t[0][0] * s
    R = np.where(np.isnan(R), np.nanmin(R) if np.isfinite(R).any() else 0, R)
    for _ in range(int(3 * stiff)):
        b = np.pad(R, 1, "edge")
        R = np.maximum(R, (b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:]) / 4)
    for _ in range(2):
        b = np.pad(R, 1, "edge")
        R = R * .5 + (b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:]) / 8
    dy, dz = (ys[1] - ys[0]), (zs[1] - zs[0])
    fy, fz = np.clip((q.v[:, 1] - ys[0]) / dy, 0, len(ys) - 1.001), np.clip((q.v[:, 2] - zs[0]) / dz, 0, len(zs) - 1.001)
    j, i = fy.astype(int), fz.astype(int)
    a, b = fy - j, fz - i
    A, B, C, D = R[i, j], R[i, j + 1], R[i + 1, j], R[i + 1, j + 1]
    X = (A * (1 - a) + B * a) * (1 - b) + (C * (1 - a) + D * a) * b
    gy, gz = ((B - A) * (1 - b) + (D - C) * b) / (dy * CM), ((C - A) * (1 - a) + (D - B) * a) / (dz * CM)
    N = unit(np.stack([np.full(len(X), float(s)), -gy * s, -gz], 1))
    q.v = np.stack([X * s, (y + q.v[:, 1] * s) * CM, zz + q.v[:, 2] * CM], 1) + N * ((part.v[:, 0] + lift) * CM)[:, None]
    q.uv = q.uv * CM
    q = o.weights(q, smooth=0)
    o.layer(q, label, None, False, grow=grow)
    return q


def lacing(o, c, fa, fb, n=6, mt="leather #c9a878", r=.16, ends=9, label=None):
    """thong laced crosswise between two rows of holes on c; fa(t), fb(t): places for t 0 (top) .. 1"""
    t = np.linspace(0, 1, n)
    A, B = fa(t), fb(t)
    for i in range(n - 1):
        braid_on(o, c, np.linspace(A[i], B[i + 1], 5), mt, r, .10, gap=1.2, label=label or c.label + "_laces")
        braid_on(o, c, np.linspace(B[i], A[i + 1], 5), mt, r, .28, gap=1.2, label=label or c.label + "_laces")
    if ends:
        P, N = c.at(np.stack([A[-1], B[-1]]), c.thick + .2 * CM)
        o.layer(strands(P, N * .4 + (0, 0, -1), [ends, ends * .8], r * .9, 5, 4, .8, None, mt, o._from(c, P), 3, .2, taper=.8), label or c.label + "_laces", None, False, grow=False)


def tassel_ring(o, bone="LLeg", t=.56, length=9, mats=("red",), width=1.4, gap=.55, r=.16, seed=0, label="fringes", band=None):
    """woollen fringe hanging from a band round an arm or leg (Inca nobles and soldiers, Mapuche horsemen). bone: LArm RArm LLeg RLeg, t: share of the limb"""
    p, P, N = o.band(bone, t, width, stuff(band or mats[0], "wool"), label=label, thick=.3)
    Q = evenly(P, gap, True)
    M = N[((Q[:, None] - P[None]) ** 2).sum(2).argmin(1)]
    q = strands(np.repeat(Q, 2, 0) + np.tile([[0, 0, .01], [0, 0, -.03]], (len(Q), 1)), np.repeat(M, 2, 0) * .28 + (0, 0, -1), length * RNG(seed).uniform(.85, 1.08, 2 * len(Q)), r, 4, 3, .75, None, stuff(mats[0], "wool"), None, seed, .07)
    if len(mats) > 1:
        q.mats = [stuff(m, "wool") for m in mats]
        k = len(q.fs) - 1
        q.mi = (np.arange(k) // (k // (2 * len(Q)))) // 6 % len(mats)
    o.layer(o.weights(q, smooth=0), label, None, False, grow=False)


def shoulder_strap(o, c, side=1, mat=None, width=4.6, y=(.80, 1.52), button="brass", label=None):
    """cloth strap on the shoulder of coat c, buttoned near the collar"""
    u = np.linspace(y[0], y[1], 9)
    zr, xr = ridge(o, u)
    x = np.linspace(-.5, .5, 5) * width * CM
    B = np.stack([xr[:, None] + x[None], np.repeat(u[:, None] * side, 5, 1), np.repeat(zr[:, None] + .1, 5, 1)], -1)
    o.panel(c, B, mat or c.part.mats[0], lift=.06, thick=.28, label=label or c.label + "_trim")
    if button:
        o.buttons(c, B[:1, 2], button, .7, .35, "dome")


# ================================================================ jackets and coats
def _jacket(o, label, m, hem, gap, ease, straight, sleeve, arm, full, neck=7.6, rag=0.0, holes=0.0, seed=0, **kw):
    return make(o, "top", label, m, hem=hem, ease=dict(zip(("chest", "waist", "hip"), ease)), straight=straight, sleeve=sleeve, arm=arm, neck=(neck, 0), front=gap, full=full, slack=(1.0, 1.05),
                rag={**({"hem": rag} if rag else {}), **({"cuff": rag * .8} if rag and sleeve else {})}, holes=holes, seed=seed, **kw)


def chaqueta(o, mat="#2b2420", style="chinaco", trim="silver rough=.5", buttons="silver", embroidery=2, open_=1.0, hem=None, sleeve=.95, collar=True, rag=0.0, holes=0.0, patches=0, fabric=None, seed=0, label="jacket", **kw):
    """short riding jacket, open in front. style: chinaco (1840-70: roomy, rows of silver buttons on both fronts, sleeves buttoned at the wrist), charro (1880 on: narrow, square braid down the fronts and sleeves), plain (cotton or cloth jacket of the people).
    embroidery 0 none, 1 borders, 2 with ornaments on breast, back and sleeves; open_: 1 = shows the shirt, .2 = nearly closed; trim: silver, gold or a colour"""
    ch, pl = style == "charro", style == "plain"
    m = stuff(mat, "wool", dirt=.3, wear=.35)
    c = _jacket(o, label, m, hem or (7.78 if ch else 7.60 if not pl else 7.2), [("neck", .4 + 1.0 * open_), (9.7, .3 + 2.8 * open_), (8.7, .3 + 5.0 * open_), (7.4, .3 + 7.0 * open_)], (2.0, 2.2, 3.0) if not pl else (2.8, 3.6, 4.2), .25 if not pl else .6, sleeve,
                (1.9, 1.5, 1.3) if ch else (2.5, 2.4, 2.2), (1.03, 1.05, 1.02) if not pl else (1.07, 1.12, 1.06), rag=rag, holes=holes, seed=seed, fabric=fabric or (None if pl else "broadcloth"), **kw)
    t = stuff(trim, "wool") if trim else None
    if collar:
        o.collar(c, 2.6, fall=4.4, point=.8, spread=.5, thick=.26, open_=.8)
    if pl or not embroidery:
        for e in ("front", "hem", "cuff"):
            hemline(o, c, e, 1.4)
    else:
        for e in ("front", "hem", "cuff"):
            o.trim(c, e, t, .7, None, .15, .12, .04, False)
    for s in (1, -1):
        fn, L = along_edge(o, c, "front", s)
        if pl:
            if s > 0 and buttons:
                o.buttons(c, fn(np.arange(3, L - 3, 6.0), 1.6), buttons, .75, .1, "flat")
            continue
        if embroidery:
            border(o, c, "front", "greca" if ch else "loops", t, .22, 1.7, 2.2 if ch else 2.0, 3.2 if ch else 2.8, s, 5.5, 1.5)
        if buttons and not ch:
            o.buttons(c, fn(np.arange(6.0, L - 2, 3.4), 4.6), buttons, .95, .1, "dome")
            o.buttons(c, o.on_arm(c, np.linspace(sleeve - .24, sleeve - .03, 6), np.full(6, 128.0), s), buttons, .75, .1, "dome")
        if embroidery:
            border(o, c, "cuff", "loops" if not ch else "greca", t, .22, 1.7, 2.0, 2.8, s, 0, 0)
        if ch:
            u = np.linspace(.10, sleeve - .10, 160)
            v = np.clip(np.sin(2 * np.pi * u * 58 / 3.2) * 6, -1, 1) * 1.1
            B = o.on_arm(c, u, 92 + np.degrees(v / 5.6), s)
            braid_on(o, c, B, t, .22, gap=.55)
            for q in (-2.4, 2.4):
                braid_on(o, c, o.on_arm(c, u[::4], np.full(40, 92 + np.degrees(q / 5.6)), s), t, .20)
        if embroidery > 1:
            embroider(o, c, "scroll", s * (11.5 if not ch else 12), 9.25, 15, t, .24, turn=-s * 8)
            if not ch:
                embroider(o, c, "spray", limb=("arm", .25, 90), size=17, mt=t, r=.24, side=s, turn=180)
    if embroidery > 1 and not pl:
        embroider(o, c, "flower", 0, 9.5, 24, t, .26, True)
        for s in (1, -1):
            embroider(o, c, "scroll", s * 12.5, 8.6, 14, t, .24, True, turn=s * 12)
    if ch and buttons:                                           # botonadura: pairs of buttons joined by a chain
        fa, L = along_edge(o, c, "front", 1)
        fb, _ = along_edge(o, c, "front", -1)
        for u in (11.0, 15.0, 19.0)[: 3 if open_ > .4 else 2]:
            A, B = fa([u], .9), fb([u], .9)
            o.buttons(c, np.concatenate([A, B]), buttons, 1.1, .1, "dome")
            P, N = c.at(np.concatenate([A, B]), c.thick + .5 * CM)
            mid = P.mean(0) + (.10, 0, -.10)
            q = tube(path([P[0], mid, P[1]], 14), .17 * CM, 5, stuff(buttons, "silk"))
            o.layer(o.weights(q, smooth=0), label + "_braid", None, False, grow=False)
    if pl:
        o.pocket(c, 8.5, 8.0, 11, 11, 0, swell=.3), o.pocket(c, -8.5, 8.0, 11, 11, 0, swell=.3)
    for i in range(patches):
        patch(o, c, limb=("arm", [.52, .30, .62][i % 3], 120), side=1 if i % 2 else -1, w=9, h=10, mt=tone(m, 1.35), seed=seed + i)
    return c


def coatee(o, mat="#2a3a5e", facing="#9b2a22", buttons="brass", open_=.5, tails=True, rag=3.0, holes=.25, missing=.3, patches=1, straps=True, piping=None, collar=4.6, sleeve=.955, seed=0, label="coatee", **kw):
    """soldier's short-tailed jacket of the wars of independence, worn to rags: facing colour on collar, cuffs, turnbacks. open_: 0 buttoned, 1 hangs wide open; rag, holes 0 = new; missing: share of lost buttons; tails=False: round jacket"""
    m, f = stuff(mat, "broadcloth", dirt=.5, wear=.6), stuff(facing, "broadcloth", dirt=.45, wear=.5) if facing else None
    zf, zb = 7.72, (6.25 if tails else 7.62)

    def f_hem(P, old):
        a = np.abs(o.angle(P))
        z = zf + (zb - zf) * step(a, 82, 118)
        return np.where(old <= -.9999, old, z - P[:, 2])
    red = (lambda P: np.where(P[:, 2] < 7.45, np.where(np.abs(o.angle(P)) > 100, (np.abs(180 - np.abs(o.angle(P))) - 52 + 30 * step(P[:, 2], 6.3, 7.45)) * -.02, 1.0), 1.0)) if tails and f else None
    c = _jacket(o, label, m, zb, [("neck", .06 + .8 * open_), (9.8, .06 + 1.6 * open_), (8.6, .06 + 4.0 * open_), (7.6, .3 + 6.0 * open_)], (1.9, 1.7, 2.4), .15, sleeve, (2.1, 2.2, 1.9), (1.03, 1.06, 1.04), rag=rag, holes=holes, seed=seed,
                cuts={"hem": f_hem}, vents=[(180, 7.8, 1.6)] if tails else (), areas=[(red, f)] if red else (), **kw)
    if f:
        o.collar(c, collar, mat=f, thick=.35, open_=.3 + open_ * 2.0, spread=.35 + open_ * .5)
        if not rag or seed % 3 != 2:
            o.cuffs(c, 8, f, buttons=2, button=buttons)
    if piping:
        o.trim(c, "front", stuff(piping, "broadcloth"), .5, None, 0, .15, .03)
    q = RNG(seed + 21)
    for s in (1, -1):
        fn, L = along_edge(o, c, "front", s)
        u = np.linspace(2.0, L - 2.5, 9)
        if s > 0:
            k = q.random(9) > missing
            o.buttons(c, fn(u[k], 1.7), buttons, .85, .1, "dome")
        else:
            for x in u:
                seam(o, c, fn(np.linspace(x, x, 5), np.linspace(.7, 2.8, 5)), .45, tone(m, .55), .05)
        if straps:
            shoulder_strap(o, c, s, f or m, button=buttons)
        if rag:
            threads(o, c, "cuff", 18, 3.5, seed=seed + s, side=s)
    if rag:
        threads(o, c, "hem", 50, 4, seed=seed)
    for i in range(patches):
        patch(o, c, limb=("arm", [.50, .30][i % 2], 120), side=1 if (i + seed) % 2 else -1, w=8, h=9, mt=tone(m, [1.5, .6][i % 2]), seed=seed + i, stitch="cotton #d8ceb4")
    return c


def saco(o, mat="#4a4238", open_=.7, hem=6.35, buttons="horn", lapel=8.0, pockets=True, collar=3.0, sleeve=.955, rag=0.0, holes=0.0, patches=0, seed=0, label="saco", **kw):
    """town jacket of 1880-1955 (saco), worn by macheteros, cristeros, guerrillas and farmers. open_: 0 buttoned .. 1 hangs open; patches: at the elbows"""
    m = stuff(mat, "wool", dirt=.35, wear=.45)
    c = _jacket(o, label, m, hem, [("neck", 3.2), (9.6, 1.2 + 3 * open_), (8.6, .05 + 4.5 * open_), (7.6, .05 + 5.5 * open_), (hem, 1.2 + 6.5 * open_)], (2.6, 3.0, 3.2), .45, sleeve, (2.8, 2.8, 2.4), (1.04, 1.07, 1.05), 7.8, rag=rag, holes=holes, seed=seed, **kw)
    o.collar(c, collar, fall=4.6, point=.5, spread=.8, thick=.28, open_=1.5, reach=1.5)
    for e in ("front", "hem", "cuff"):
        hemline(o, c, e, 1.2)
    for s in (1, -1):
        fn, L = along_edge(o, c, "front", s)
        u, w = np.linspace(1.0, 27.0, 14), np.linspace(-.02, 1, 6)
        k = np.interp(u, [1, 6.5, 8.0, 9.0, 27], [lapel * .8, lapel, lapel * .96, lapel * .88, .6])
        o.panel(c, fn(np.repeat(u[:, None], 6, 1), w[None] * k[:, None]), m, lift=.10, thick=.28, swell=.25)
        o.buttons(c, o.on_arm(c, np.linspace(sleeve - .09, sleeve - .03, 3), np.full(3, 135.0), s), buttons, .55, .08, "flat")
    fn, L = along_edge(o, c, "front", 1)
    o.buttons(c, fn(np.array([30.0, 40.0, 50.0])[np.array([30.0, 40.0, 50.0]) < L - 6], 2.0), buttons, 1.0, .1, "flat")
    if pockets:
        o.pocket(c, 13, 7.35, 14, 14, 4.5, button=None, swell=.4), o.pocket(c, -13, 7.35, 14, 14, 4.5, button=None, swell=.4)
        o.flat(c, 7.0, 14.5, 9.18, 9.36, m, thick=.2)
    if patches:
        for s in (1, -1)[:patches]:
            patch(o, c, limb=("arm", .52, 120), side=s, w=10, h=13, mt=tone(m, .6), seed=seed)
    return c


# ================================================================ quilts, hides, feathers: body armour of the New World
def seam_field(kind, size, u, v):
    """0 on the seams of a quilt, 1 in the middle of its fields"""
    s = lambda x: np.abs(np.sin(np.pi * x / size))
    if kind == "bars":
        return s(u)
    if kind == "rows":
        return s(v)
    if kind == "squares":
        return np.minimum(s(u), s(v))
    return np.minimum(s((u + v) / 2 ** .5), s((u - v) / 2 ** .5))


def w_quilt(ground="cream", thread="brown", kind="diamond", size=6.0, n=2, px=10, groove=.20, seed=0):
    """quilted cloth or hide with its stitches: diamond, squares, bars (upright), rows"""
    p = size * (2 ** .5 if kind == "diamond" else 1)
    L = Loom(p * n, p * n, ground, px)
    X, Y = np.meshgrid(L.x, L.y)
    L.a = L.a * (1 - groove + (groove + .04) * np.clip(seam_field(kind, size, X, Y) * 2.4, 0, 1))[..., None]
    D = [((X + Y) / 2 ** .5, (X - Y) / 2 ** .5), ((X - Y) / 2 ** .5, (X + Y) / 2 ** .5)] if kind == "diamond" else ([(X, Y)] if kind != "rows" else []) + ([(Y, X)] if kind != "bars" else [])
    for a, b in D:
        d = np.abs((a / size + .5) % 1 - .5) * size
        L.paint((d < .11) & (np.mod(b, .9) < .56), thread)
    return L.yarn("warp", .03, seed)


def puffed(kind="diamond", size=6.0, depth=.5):
    """hook after=... of make(): the fields of a quilt swell, depth in cm"""
    def fn(o, c):
        p, uv = c.part, np.zeros((len(c.part.v), 2))
        uv[p.lv] = p.uv / CM
        p.v = p.v + p.normals() * (depth * CM * (seam_field(kind, size, uv[:, 0], uv[:, 1]) ** .55 - .6))[:, None]
    return fn


def layers_seen(o, c, edges=("hem", "armhole"), mt=None, n=2, thick=.32):
    """the cut edges of several layers of hide showing below each other"""
    for e in edges:
        for k in range(n):
            try:
                o.trim(c, e, mt or tone(c.part.mats[0], .75), .55, None, -.42 - .3 * k, thick, -.22 - .24 * k, False)
            except ValueError:
                pass


def escaupil(o, mat="#d3c6a4", kind="bars", size=4.6, hem="seat", sleeve=None, border=None, thread="#8c7c5e", ties=True, puff=.7, open_side=False, seed=0, label="escaupil", **kw):
    """quilted cotton armour two fingers thick: ichcahuipilli of Tlaxcala and the Aztecs, escaupil of conquistadors, bandeirantes and Henrique Dias's men. kind: bars, diamond, squares; hem: seat, hip, thigh; sleeve: None or a share (.3 short, .9 long); border: colour of the binding; ties: closed with bows in front"""
    m = mat if mat in DEFINED else woven("quilt", "cotton", .45, .4, ground=hue(mat.split()[-1] if mat.startswith("cotton") else mat), thread=thread, kind=kind, size=size)
    c = _jacket(o, label, m, hem, [("neck", .3), (Z(hem), .3 if not ties else .8)] if ties else None, (2.6, 2.8, 3.6), .6, sleeve, (3.2, 3.0, 2.4), (1.02, 1.03, 1.04), 8.6, seed=seed, fabric="quilt", thick=1.5, armhole=3.0, after=puffed(kind, size, puff), vents=[(180, "hip", 1.0)] if Z(hem) < 6.6 else (), **kw)
    b = stuff(border, "cotton", dirt=.4) if border else tone("cotton " + hue(mat if mat[0] == "#" or mat in PAL else "#d3c6a4"), .82, dirt=.45)
    for e in ("neck", "armhole", "cuff", "hem", "front", "vent0"):
        o.trim(c, e, b, 1.4, None, 0, .22, .05)
    if ties:
        fa, L = along_edge(o, c, "front", 1)
        fb, _ = along_edge(o, c, "front", -1)
        for u in np.linspace(3.5, min(L - 8, 46), 5):
            bow(o, c, fa([u], .8)[0], fb([u], .8)[0], b, seed + int(u))
    return c


def bow(o, c, A, B, mt="cotton #d8ceb4", seed=0, r=.26, size=2.6, ends=6.0):
    """two tapes tied in a bow between the places A and B on c"""
    P, N = c.at(np.stack([A, B]), c.thick + .25 * CM)
    m, n = P.mean(0) + N.mean(0) * .35 * CM, unit(N.mean(0))
    a = unit(P[1] - P[0]) if np.linalg.norm(P[1] - P[0]) > .02 else np.array([0, 1.0, 0])
    dn = np.array([0, 0, -1.0])
    q = [tube(path([P[0], m, P[1]], 8), r * .8 * CM, 5, mt), ball(r * 1.9 * CM, mt, 8).move(*m)]
    for k in (1, -1):
        t = np.linspace(0, 2 * np.pi, 12)
        lp = m + (a * k * size * .5 * CM)[None] * (1 - np.cos(t))[:, None] + dn[None] * (np.sin(t) * size * .30 + .35 * (1 - np.cos(t)))[:, None] * CM + n[None] * (.25 * (1 - np.cos(t)))[:, None] * CM
        q.append(tube(lp, r * .8 * CM, 5, mt))
    q = join(q)
    q.w = o._from(c, np.repeat(m[None], len(q.v), 0))
    o.layer(q, c.label + "_ties", None, False, grow=False)
    s = strands(np.stack([m, m]), np.stack([a * .5 + dn, -a * .4 + dn]), [ends, ends * .8], r * .8, 5, 4, .85, None, mt, o._from(c, np.stack([m, m])), seed, .12, taper=.95)
    o.layer(s, c.label + "_ties", None, False, grow=False)


def cuera(o, mat="#c39a60", hem=4.7, trim="#7d2a20", size=6.5, kind="diamond", pockets=True, collar=3.2, open_=.4, thread="#6e4526", layers=2, seed=0, label="cuera", **kw):
    """leather coat of the presidial lancers of New Spain (soldado de cuera, 1650-1820): up to seven layers of hide quilted together, no sleeves, wide skirts split behind and at the sides, bound edges, embroidered pockets. Worn over a jacket. hem 4.7 = above the knee, "seat" = the short one after 1800"""
    m = woven("quilt", "hide", .4, .6, ground=hue(mat), thread=thread, kind=kind, size=size, groove=.26)
    c = _jacket(o, label, m, hem, [("neck", .5 + open_), ("waist", .4 + open_), ("hip", 1.5 + 2 * open_), (Z(hem), 4 + 6 * open_)], (3.4, 3.4, 5.0), .55, None, (3, 3, 3), (1.01, 1.0, 1.06), 8.8, seed=seed, fabric="hide", thick=1.5, armhole=3.2, flare=10,
                vents=[(180, "hip", 3.0), (94, "hip", 2.2), (-94, "hip", 2.2)] if Z(hem) < 6 else [(180, "hip", 1.5)], after=puffed(kind, size, .42), **kw)
    t = stuff(trim, "leather", rough=.7, wear=.6)
    layers_seen(o, c, ("hem", "armhole"), "leather #a87f4c rough=.8 wear=.4", layers)
    for e in ("neck", "armhole", "hem", "front", "vent0", "vent1", "vent2"):
        o.trim(c, e, t, 1.5, None, 0, .22, .05)
        if e in ("hem", "front"):
            for s in ((1, -1) if e == "front" else (None,)):
                border(o, c, e, "stitch", "#e2d3a8", .09, 2.6, 0, side=s, start=2, end=2)
    if collar:
        o.collar(c, collar, mat=t, thick=.4, open_=.6 + open_)
    fa, L = along_edge(o, c, "front", 1)
    fb, _ = along_edge(o, c, "front", -1)
    for i, u in enumerate(np.linspace(3, 38, 6)):
        bow(o, c, fa([u], 1.0)[0], fb([u], 1.0)[0], "leather #d8b988", seed + i, .22, 2.4, 7)
    if pockets:
        for s in (1, -1):
            o.pocket(c, s * 12.5, 6.75, 16, 14, 6.0, tone("leather " + hue(mat), 1.05, wear=.5, rough=.75), button=None, swell=.4, point=1.5)
            embroider(o, c, "flower", s * 12.5, 6.05, 8.5, "#8c2b22", .16)
            embroider(o, c, "cross", s * 12.5, 6.60, 4.2, "#e2d3a8", .14)
    return c


def w_hide(ground="#b58a58", paint="red", dark="black", light="white", motif="star", w=124, h=74, seed=0):
    """painted rawhide of Lautaro's time: great morning star (star), zigzag bands (zigzag), stepped crosses (cross) or broad stripes (lines) in earth colours"""
    L = Loom(w, h, ground, 6)
    X, Y = np.meshgrid(L.x, L.y)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    e = ((vnoise(P, 1.3, seed) - .5) * 1.1 + (vnoise(P, 5.0, seed + 2) - .5) * 1.0).reshape(X.shape)      # brush edges
    worn = (vnoise(P * (1, .35), 1.1, seed + 4) * .6 + vnoise(P, 7.0, seed + 5) * .55).reshape(X.shape) < .80
    L.a *= (.86 + .28 * vnoise(P, 9.0, seed + 7).reshape(X.shape))[..., None]
    put = lambda m, c: L.paint(m & worn, c)
    for cx in (0, w / 2, -w / 2):
        x, y = X - cx, Y - 9
        r, a = np.hypot(x, y), np.arctan2(y, x)
        if motif == "star":
            k = np.abs(((a / (np.pi / 4)) + .5) % 1 - .5) * 2     # 0 on the eight rays
            put(r + e < 17.5, dark), put(r + e < 16.3, light), put(r * (1 + 1.5 * k) + e < 15.6, paint), put(r + e < 3.4, dark), put(r + e < 2.0, light)
        if motif == "cross":
            s = np.maximum(np.abs(x), np.abs(y)) + np.minimum(np.abs(x), np.abs(y)) * .9
            q = np.floor((np.abs(x)) / 3.2) + np.floor((np.abs(y)) / 3.2)
            put(q + e * .1 < 5.4, dark), put(q + e * .1 < 4.4, light), put(q + e * .1 < 3.4, paint), put(q + e * .1 < 1.4, dark)
    if motif == "lines":
        t = np.mod(X + 7, 14)
        put(t + e * .7 < 7, paint), put(np.abs(t - 7.6 + e * .5) < .8, light)
    if motif == "zigzag":
        for y0, c, t in ((12, paint, 4.0), (3, dark, 2.6), (-4, light, 2.0)):
            put(np.abs(Y - y0 - np.abs(np.mod(X, 12) - 6) * 1.1 + 3 + e) < t, c)
    z = Y + h / 2
    put((z > 2.0) & (z < 13 + e), dark), put((z > 3.4 + e * .5) & (z < 3.4 + np.abs(np.mod(X, 9) - 4.5) * 1.9), light), put((z > 13.2 + e * .4) & (z < 15.0), paint)
    return L


def coselete(o, paint="red", motif="star", mat="#b58a58", hem=5.35, layers=2, sleeve=None, sides=True, seed=0, label="coselete", **kw):
    """leather armour of the Mapuche in Lautaro's time (1550-1650): several hides of sea lion, guanaco or cow laid on each other like a stiff tunic, painted, open and laced at the sides. motif: star, zigzag, cross, lines, or None for bare hide"""
    m = woven("hide", "hide", .4, .7, ground=hue(mat), paint=paint, motif=motif, seed=seed) if motif else "leather %s rough=.7 wear=.7" % hue(mat)
    c = make(o, "top", label, m, fabric="hide", thick=1.3, hem=hem, sleeve=sleeve, arm=(4, 4.5, 4.5), armhole=1.0, ease=dict(chest=3.0, waist=3.4, hip=4.4), straight=.85, flare=6, neck=(9.0, 0), full=(1.01, 1.0, 1.03), slack=(1.0, 1.0),
             vents=[(90, "waist", 1.6), (-90, "waist", 1.6)] if sides else (), flat=lambda o_, c_: flat_tube(o, c_, hem, (10.85 - Z(hem)) / CM, w=124), seed=seed, **kw)
    layers_seen(o, c, ("hem", "armhole") if sleeve is None else ("hem", "cuff"), "leather #8a6238 rough=.8 wear=.4", layers)
    for e in ("neck", "armhole", "hem", "cuff", "vent0", "vent1"):
        border(o, c, e, "stitch", "leather #e0c79a", .13, 1.1, 0, start=.5, end=.5) if e in ("neck", "hem") else o.trim(c, e, "leather #7a5430 rough=.75", 1.0, None, 0, .2, .04)
    for s in (1, -1):                                            # thongs across the open sides and over the shoulders
        for z in (7.6, 6.7, 5.95):
            if sides and z > Z(hem) + .3:
                a = np.radians(np.array([80, 100]))
                p, n = o.spot(np.array([76.0, 104.0]) * s, z)
                o.cord([p[0] + n[0] * .02, (p[0] + p[1]) / 2 + (n[0] + n[1]) * .05, p[1] + n[1] * .02], .28, "leather #d2b080", False, label=label + "_laces")
        y = np.linspace(.86, 1.40, 7) * s
        zr, xr = ridge(o, np.abs(y))
        stitches(o, c, np.stack([xr, y, zr + .15], 1), "leather #e0c79a", 1.0, .5, .13, .02, cross=True)
    return c


def plumage(o, c, mats=("feather #a8372a",), size=5.4, gap=2.6, zone=None, keep=None, tilt=.17, wild=.13, lift=.05, seed=0, label=None):
    """covers a garment with overlapping feathers. mats: materials; zone(places) -> number of the material per feather (default: mixed); keep(places) -> True where feathers grow; size: cm long, gap: cm between them"""
    p = c.part
    t, own = p.tris()
    q, B0 = RNG(seed), p.at["base"]
    V = p.v[p.lv[t]]
    ar = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1) / 2
    n = int(ar.sum() / (gap * CM) ** 2 * 5)
    i = q.choice(len(t), n, p=ar / ar.sum())
    a, b = np.sqrt(q.random(n)), q.random(n)
    k = np.stack([1 - a, a * (1 - b), a * b], 1)
    P = (V[i] * k[..., None]).sum(1)
    cell, taken, ok = gap * CM, {}, []
    for j, r in enumerate(P):                                    # evenly spread
        g = tuple(np.floor(r / cell).astype(int))
        if all(((r - P[m]) ** 2).sum() > cell * cell * .72 for d in np.ndindex(3, 3, 3) for m in taken.get((g[0] + d[0] - 1, g[1] + d[1] - 1, g[2] + d[2] - 1), ())):
            taken.setdefault(g, []).append(j)
            ok.append(j)
    P, k, i = P[ok], k[ok], i[ok]
    tri = p.lv[t[i]]
    B = (B0[tri] * k[..., None]).sum(1)
    if keep is not None:
        m = keep(B)
        P, k, i, tri, B = P[m], k[m], i[m], tri[m], B[m]
    N = unit((p.normals()[tri] * k[..., None]).sum(1))
    S, E, H = o.arm_axis()
    w = o.b.arm(B)[:, None]
    D = np.array([0, 0, -1.0]) * (1 - w) + unit(H - S) * np.stack([np.ones(len(B)), np.where(B[:, 1] < 0, -1, 1), np.ones(len(B))], 1) * w
    D = unit(D - N * (D * N).sum(1, keepdims=True) + q.normal(0, wild, (len(B), 3)))
    D = unit(D - N * (D * N).sum(1, keepdims=True) + N * tilt)
    S_ = unit(np.cross(N, D))
    M = unit(np.cross(D, S_))
    W = {b_: (x[tri] * k).sum(1) for b_, x in p.w.items()}
    x = np.array([0, .34, .74, 1.0])[:, None] * np.ones(3) * size
    y = np.array([.07, .25, .22, .02])[:, None] * np.array([-1, 0, 1.0]) * size
    z = np.array([0, .055, .05, .0])[:, None] * np.array([.1, 1, .1]) * size
    f = grid(np.stack([x, y, z], -1), mat=mats[0])
    f = f if f.normals()[:, 2].sum() > 0 else f.flip()
    z_ = zone(B).astype(int) if zone else q.integers(0, len(mats), len(B))
    out = []
    for j, mt in enumerate(mats):
        s = z_ == j
        if s.any():
            out.append(many(f.copy().mat(mt), P[s] + N[s] * (c.thick + lift * CM), D[s], S_[s], M[s], {b_: v[s] for b_, v in W.items()}, q.uniform(.85, 1.15, s.sum()), .13, seed))
    top = p.copy()
    top.v = p.v + p.normals() * (c.thick + (lift + size * tilt * .75) * CM)
    o.layer(join(out), label or c.label + "_feathers", None, False, grow=top)


def feather_suit(o, color="#a8372a", second="#dcd2ba", bands="wrists", legs=.90, sleeve=.93, size=5.4, gap=2.6, seed=0, label="feathersuit"):
    """tlahuiztli: close-fitting suit of a warrior of Tlaxcala or Mexico, arms and legs covered with feathers. bands: "wrists" (rings of the second colour at wrists, ankles and waist), "half" (second colour below the waist), "spots", None. Put loincloth(o) over it"""
    base = tone("cotton " + hue(color), .62, dirt=.4)
    l = trousers(o, base, legs, .42, label=label, band=False, hem=False, seed=seed, h=.21)
    t = _jacket(o, label, base, 6.7, None, (1.6, 1.8, 1.6), .2, sleeve, (1.8, 1.7, 1.2), (1.03, 1.05, 1.02), 7.4, seed=seed, h=.21)
    m = ["feather " + hue(color), "feather " + hue(second)]

    def zone(P, leg):
        s = o.limb_place(P, "leg" if leg else "arm")[0]
        on = (o.b.arm(P) > .5)
        if bands == "wrists":
            return (s > legs - .10) * 1 if leg else np.where(on, s > sleeve - .13, np.abs(P[:, 2] - 8.0) < .32) * 1
        if bands == "half":
            return np.ones(len(P)) if leg else np.where(on, s > .5, P[:, 2] < 8.6) * 1
        if bands == "spots":
            return (vnoise(P, .75, seed) > .60) * 1
        return np.zeros(len(P))
    plumage(o, l, m, size, gap, lambda P: zone(P, True), lambda P: P[:, 2] < 7.6, seed=seed)
    plumage(o, t, m, size, gap, lambda P: zone(P, False), seed=seed + 1)
    return t, l


# ================================================================ loincloths, tunics, wrapped cloths
def hang_uv(q, angle, h):
    """uv of a hanging end: across from its middle, up from its lower end; h: height of the pattern in cm (its middle is uv 0)"""
    a = math.radians(angle)
    v = q.v[q.lv]
    q.uv = np.stack([-v[:, 0] * math.sin(a) + v[:, 1] * math.cos(a), v[:, 2] - q.v[:, 2].min() - h * CM / 2], 1)
    return q


def w_ends(ground="white", band="red", dark="black", accent="yellow", w=24, h=40, motif="steps", tall=11, seed=0):
    """end of a loincloth, sash or tilma with a figured border (its lower edge at the lower edge of the picture)"""
    L = Loom(w, h, ground, 8)
    L.stripes([(dark, .8), (band, 1.6), (accent, .6), (band, tall - 5), (accent, .6), (band, .8), (dark, .6)], -h / 2, True)
    L.band(MOTIF[motif], dict(x=dark, o=accent), -h / 2 + 3.4, tall - 5.8, .8, True)
    return L.yarn("warp", .05, seed)


def loincloth(o, mat="white", ends="figured", front=47, back=40, width=19, band="red", accent="yellow", z=7.62, knot=True, seed=0, label="loincloth"):
    """maxtlatl of Mexico, wara of the Andes: cloth between the legs and round the hips, its ends hanging in front and behind. ends: "figured" border or "plain"; back=0: none behind"""
    m = stuff(mat, "cotton", dirt=.4)
    b = trousers(o, m, .045, .3, waist=z + .10, label=label, band=False, hem=False, seed=seed, ease={0: .7, .1: .8}, full=(1.02, 1.02))
    sash(o, m, 8.5, z, None, folds=4, depth=.55, seed=seed, label=label)
    e = woven("ends", "cotton", .4, ground=hue(mat), band=band, accent=accent, w=width * 1.4) if ends == "figured" else m
    for a, l in ((0, front), (180, back)):
        if l:
            q = o.hang(a, z + .10, l, width, e, 3, .8, 1.12, 0, sway=.6, label=label, seed=seed + a, wave=1.2)
            hang_uv(q, a, 40)
    if knot:
        o.knot(4, z + .04, 6.5, m, label=label, seed=seed)
    return b


def uncu(o, kind="chess", hem="knee", belt=None, w=132, cell=10.5, border_=True, seed=0, label="uncu", dirt=.3, **colors):
    """sleeveless knee-long tunic of the Inca and of Andean nobles up to 1780. kind: chess (the army's black and white chequer with red stepped yoke), key, tocapu (royal, full of little squares), band (one colour with a band of squares), plain; colours: red dark light gold blue; belt: a chumpi over it (True or material)"""
    H = round((10.85 - Z(hem)) / CM, 1)
    m = woven("uncu", dirt=dirt, kind=kind, w=w, h=H, cell=cell, **colors)
    c = make(o, "top", label, m, fabric="wool", hem=hem, sleeve=.135, arm=(4.0, 6.0, 7.0), ease=dict(chest=3.4, waist=4.4, hip=5.0), straight=.92, flare=4, neck=(8.6, 9), full=(1.05, 1.04, 1.12), slack=(1.01, 1.0), pins=("neck",),
             cinch=("waist",) if belt else (), flat=lambda o_, c_: flat_tube(o, c_, hem, H, w=w), seed=seed)
    for e, t in (("neck", 1.0), ("cuff", 1.2), ("hem", 1.2)):
        o.trim(c, e, stuff(colors.get("gold", "yellow"), "wool", dirt=.3), t, None, 0, .14, .04) if border_ else hemline(o, c, e, t)
    if belt:
        woven_belt(o, None if belt is True else belt, seed=seed)
    return c


def chiripa(o, mat=None, style="skirt", hem=2.9, waist=8.25, open_at=24, length=.50, sag=17, seed=0, label="chiripa", fringe_=0.0, **kw):
    """cloth of the pampas. skirt: wrapped round the hips to the calf like a kilt (Mapuche, Ranqueles, early gaúchos); legs: drawn through between the legs and held by the belt, a baggy sack open at the sides, over lace-edged drawers (gaúchos 1820-70). mat: default woven("pampa"); hem: height (skirt); open_at: angle of the overlap"""
    m = stuff(mat or woven("pampa"), "wool", dirt=.35)
    pw, ph = SIZES.get(m, (0, 0))
    if style == "skirt":
        c = make(o, "skirt", label, m, fabric="wool", waist=waist, hem=hem, ease=1.4, flare=6, full=(1.02, 1.20), vents=[(open_at, waist - .5, 2.4)], flat=lambda o_, c_: flat_tube(o, c_, hem, ph, 0, 7.0, False), seed=seed, **kw)
        for e in ("hem", "vent0"):
            hemline(o, c, e, 1.2)
        if fringe_:
            fringe(o, c, "hem", fringe_, mats=["wool #c8bda2"], seed=seed)
        return c

    def f_ends(P, old):                                          # high at the outer side, low between the legs
        t, a, r = o.limb_place(P, "leg")
        k = .5 + .5 * np.cos(np.radians(a - 95))
        return np.where(P[:, 2] < 7.6, (t - (length - (length - .16) * k ** 2.2)) * 6.0, -1)
    c = make(o, "legs", label, m, fabric="wool", waist=waist, length=length, crotch=sag, ease={0: 3.0, .2: 5.0, .35: 6.5, .55: 7.0}, full=(1.08, 1.16), slack=1.04, pins=("waist",), cuts={"ends": f_ends}, seed=seed, **kw)
    hemline(o, c, "ends", 1.3)
    o.trim(c, "waist", m, 3.0, None, .1, .2, .05, False)
    return c


def chamal(o, mat="#1a1719", hem=1.7, side=1, belt=True, border_="indigo", seed=0, label="chamal"):
    """dress of Mapuche women: a square of black wool round the body, pinned on one shoulder (side: 1 left), with the trariwe belt"""
    c = make(o, "mantle", label, stuff(mat, "wool", dirt=.3), shoulder=side, hem=hem, ease=2.2, flare=4, straight=.75, low=1.5, roll=False, fabric="wool", full=(1.05, 1.0, 1.20), cinch=("waist",), seed=seed)
    o.trim(c, "hem", stuff(border_, "wool"), 1.4, None, .4, .10, .03, False)
    hemline(o, c, "open", 1.2)
    if belt:
        woven_belt(o, woven("trariwe", w=9), width=9, knot=150, ends=(30, 24), seed=seed)
    silver_pin(o, 22 * side, 10.15, 2.8)
    return c


# ================================================================ bags and bundles
def pouch(w=16.0, h=18.0, d=3.0, mt="leather #5a3620", flap=0.0, low=.30, rim=True, button="brass", flap_mat=None, seed=0):
    """soft bag in cm, its back on x = 0, the middle of its upper edge at the origin; flap: cm it covers of the front. For o.put(pouch().scale(CM), angle, z)"""
    n, m = 13, 30
    t, a = np.linspace(0, 1, n), np.linspace(0, 2 * np.pi, m, endpoint=False)
    W = w / 2 * (.90 + .13 * np.sin(np.pi * t * .85)) * np.sqrt(np.clip(1 - (np.clip((t - (1 - low)) / low, 0, 1) * .80) ** 2.4, 0, 1))
    D = d * np.where(t < .7, .32 + .68 * np.sin(np.pi / 2 * t / .7), np.sqrt(np.clip(1 - ((t - .7) / .31) ** 2, .0, 1)))
    c, s = np.cos(a), np.sin(a)
    q = RNG(seed)
    dent = (vnoise(np.stack(np.meshgrid(t * 3, a * 1.2, indexing="ij"), -1).reshape(-1, 2), .9, seed).reshape(n, m) - .5) * .5 * np.sin(np.pi * t)[:, None]
    X = D[:, None] / 2 * (1 + np.sign(c) * np.abs(c) ** .75) + dent * np.maximum(c, 0)
    Y = W[:, None] * np.sign(s) * np.abs(s) ** .62
    P = np.stack([X, Y, np.repeat(-h * t[:, None], m, 1)], -1)
    g = grid(P, wrap=True, mat=mt, caps=True)
    g = g if volume_sign(g) > 0 else g.flip()
    v = g.v[g.lv]
    g.uv = np.stack([v[:, 1], v[:, 2] + h / 2], 1)
    out = [g]
    if rim:
        out.append(tube(np.stack([X[0], Y[0] * 1.02, 0 * X[0]], 1), .32, 6, mt, closed=True))
    if flap:
        k = np.linspace(-1, 1, 9)
        rows = [(0.1, .1), (D[0] * .5, .45), (D[0] + .35, .15)] + [(np.interp(f * flap / h, t, D) + .4, -f * flap) for f in (.25, .5, .75, 1.0)]
        G = np.array([[(x, w / 2 * .97 * u * (1 if z > -flap * .6 else .97), z + (0 if z > -flap * .9 else .14 * flap * u * u)) for u in k] for x, z in rows])
        f = grid(G, mat=flap_mat or mt)
        f = f if f.normals()[len(k) * 5:, 0].sum() > 0 else f.flip()
        v = f.v[f.lv]
        f.uv = np.stack([v[:, 1], v[:, 2] + h / 2], 1)
        out.append(thicken(f, .28, 0))
        if button:
            out.append(lathe([(0, .5), (.55, .42), (.8, .15), (.8, 0)][::-1], 10, button).rot("y", 90).move(rows[-2][0] + .3, 0, rows[-2][1] - .3))
    return join(out)


def volume_sign(p):
    a = p.v[p.lv[p.fs[:-1]]]
    n = np.cross(p.v[p.lv[p.fs[:-1] + 1]] - a, p.v[p.lv[p.fs[:-1] + 2]] - a)
    return (n * (p.centers() - p.v.mean(0))).sum()


def bag(o, angle=-84, z=7.15, w=18, h=20, d=4, mt="leather #5a3620 wear=.6", strap="leather #4a2f1c wear=.5", side=None, cm=2.6, flap=9, tassels=None, seed=0, label="bag", **kw):
    """bag on a strap across the body (side: shoulder of the strap, default the other one; strap=None: hangs from the belt). mt may be a woven(...) pattern; tassels: colours of a fringe below"""
    if strap:
        s = side or (1 if angle < 0 else -1)
        p, P, N = o.sling(s, angle, Z(z), cm, strap, label=label)
        if strap in SIZES:
            strap_uv(p, cm)
    b = pouch(w, h, d, mt, flap, seed=seed, **kw).scale(CM)
    b.uv = b.uv * CM
    q, M = o.put(b, angle, z, lift=.3, label=label)
    if tassels:
        y = np.linspace(-.42, .42, 13) * w
        P = np.stack([np.full(13, d * .4), y, -h + .04 * np.abs(y) ** 1.6], 1) * CM
        P = np.repeat(P @ M[:3, :3].T + M[:3, 3], 4, 0) + RNG(seed).normal(0, .012, (52, 3))
        for i, c in enumerate(tassels):
            o.layer(o.weights(strands(P[i::len(tassels)], (0, 0, -1), 6.0, .17, 4, 4, .9, None, stuff(c, "wool"), None, seed, .14), smooth=0, rigid=True), label, None, False, grow=False)
    return q


def chuspa(o, angle=-80, z=7.25, ground="crimson", seed=0, w=15, h=17, tassels=("red", "yellow", "green"), **kw):
    """woven coca bag of the Andes on a narrow band across the body"""
    m = woven("andes", ground=ground, band="white", light="black", accent="yellow", bands=1, wide=3.4, w=w * 1.05, h=h * 1.6, motifs="diamond", seed=seed)
    return bag(o, angle, z, w, h, 2.6, m, woven("chumpi", w=2.4, motif="zigzag"), cm=2.4, flap=0, tassels=tassels, seed=seed, label="chuspa", low=.12, **kw)


def lliclla(o, mat=None, side=-1, load=1.1, seed=0, label="lliclla", ends=True):
    """carrying cloth of the Andes full of food, firewood or a child on the back, knotted on the breast; side: shoulder over which it runs; load: size of the bundle"""
    m = stuff(mat or woven("andes", ground="crimson", band="indigo", second="green", bands=3, wide=6.5, w=110, h=100), "wool", dirt=.4)
    n, k = 26, 44
    ph, th = np.meshgrid(np.linspace(.02, np.pi - .02, n), np.linspace(0, 2 * np.pi, k, endpoint=False), indexing="ij")
    ax = np.array([.45 * side, .89])                            # the folds run to the shoulder and to the other armpit
    U = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], -1)
    ang = np.arctan2(np.hypot(U[..., 0], U[..., 1] * ax[1] - U[..., 2] * ax[0]), np.abs(U[..., 1] * ax[0] + U[..., 2] * ax[1]))
    tw = np.arctan2(U[..., 0], U[..., 1] * ax[1] - U[..., 2] * ax[0])
    f = np.sin(tw * 7 + 3 * vnoise(U.reshape(-1, 3), .9, seed).reshape(n, k)) * np.clip(1 - ang / 1.25, 0, 1) ** .7 * .10
    lump = (vnoise(U.reshape(-1, 3), .55, seed + 3).reshape(n, k) - .5) * .26
    R = (1 + lump * (1 - np.clip(1 - ang / 1.0, 0, 1)) - f) * load
    peak = 1 + .62 * np.clip(1 - ang / .62, 0, 1) ** 1.3        # drawn out into the two corners that are tied
    c = o.spot(180, 9.10)[0] + np.array([-.50 * load, 0, 0])
    V = U * (R * peak)[..., None] * (.66, 1.12, 1.02) + c
    g = grid(V, wrap=True, mat=m, caps=True)
    g = g if volume_sign(g) > 0 else g.flip()
    g.v = o.core.out(g.v, .02)
    v = g.v[g.lv] - c
    g.uv = np.stack([v[:, 1] * .85, v[:, 2] + np.abs(v[:, 0]) * .4], 1)
    g.w = o.weights(Part(np.clip(g.v, (-9, -.8, 8.0), (9, .8, 9.8)), lv=g.lv, fs=g.fs), smooth=6).w
    o.layer(g, label, None, False)
    K = o.spot(-6 * side, 9.35)[0]
    s = side
    top = [c + np.array([.25, .70 * s * load, 1.05 * load]), (-.45, 1.0 * s, 10.75), (.15, 1.02 * s, 10.98), (.95, .72 * s, 10.25), K]
    low = [c + np.array([.25, -.95 * s * load, -.60 * load]), o.spot(-138 * s, 8.75)[0], o.spot(-92 * s, 8.85)[0], o.spot(-45 * s, 9.1)[0], K]
    for i, P in enumerate((top, low)):
        o.bundle(np.array(P), m, 3.6, folds=5, label=label, seed=seed + i, flat=.55)
    o.knot(-6 * side, 9.35, 6.0, m, label=label, seed=seed)
    if ends:
        o.hang(-6 * side + 6, 9.25, 12, 6, m, 2, .7, 1.5, sway=2, label=label, seed=seed), o.hang(-6 * side - 6, 9.25, 10, 6, m, 2, .7, 1.5, sway=-2, label=label, seed=seed + 1)
    return g


def quipu(n=16, length=30, seed=0, main="cotton #b9a682"):
    """knotted cords of the Inca runners as a free part (units): hangs from the origin, for the hand (s.weapon(quipu(), hand="L")) or the belt (o.put(quipu(), 70, 7.9))"""
    q, out = RNG(seed), []
    x = np.linspace(-6, 6, n)
    A = np.stack([0 * x, x, -1.6 * (1 - (x / 7) ** 2)], 1)
    out.append(tube(np.concatenate([[(0, -7.5, 1.0)], A, [(0, 7.5, 1.0)]]), .34, 6, main))
    C = ["cotton #cdbb93", "cotton #8a5a34", "cotton #a5803f", "cotton #6b2a24", "cotton #e0d6bc", "cotton #4a5a6a"]
    for i, a in enumerate(A):
        l, m = length * q.uniform(.6, 1.05), C[int(q.integers(len(C)))]
        P = path([a, a + (q.normal(0, .5), a[1] * .02, -l * .5), a + (q.normal(0, .9), a[1] * .05, -l)], 9)
        out.append(tube(P, .17, 4, m))
        for z in np.sort(q.uniform(.2, .92, int(q.integers(2, 5)))):
            p = P[0] + (P[-1] - P[0]) * z
            j = int(z * 8)
            out.append(ball(.36, m, 6, (1, 1, 1.5)).move(*(P[j] + (P[j + 1] - P[j]) * (z * 8 - j))))
    return join(out).scale(CM)


def conch(L=19.0, mt="shell #e2cfae"):
    """pututu, the shell trumpet of the Chasqui, as a free part (units): mouthpiece at the origin, the shell runs to +X, its opening faces +Y"""
    a = np.linspace(0, 2 * np.pi * 5.2, 150)
    k = np.exp((a - a[-1]) * .175)
    x = L * (.04 + .74 * k ** .85)
    C = np.stack([x, np.cos(a) * k * L * .16, np.sin(a) * k * L * .16], 1)
    r = L * .215 * k + .15
    b = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    T, S, N = frames(C)
    e1 = np.array([1.0, 0, 0])
    o_ = unit(np.stack([0 * a, np.cos(a), np.sin(a)], 1))
    ribs = 1 + .05 * np.sin(a * 6)[:, None] * np.maximum(np.cos(b), 0)[None] + .13 * np.maximum(np.sin(a * 2.5), 0)[:, None] ** 6 * np.maximum(np.cos(b - .7), 0)[None] ** 3
    V = C[:, None] + (e1[None, None] * (np.sin(b) * 1.25)[None, :, None] + o_[:, None] * np.cos(b)[None, :, None]) * (r[:, None] * ribs)[..., None]
    p = grid(V, wrap=True, mat=mt)
    lip = V[-1]
    m = lip.mean(0)
    d = unit(np.cross(lip[4] - lip[0], lip[8] - lip[0]))
    fl = grid(np.stack([lip, m + (lip - m) * 1.28 + e1 * .6, m + (lip - m) * 1.42 + e1 * .2, m + (lip - m) * .9 - e1 * .3], 0), wrap=True, mat="shell #e9b8a0")
    return (p + fl + tube([(-.9, 0, 0), (1.6, 0, 0)], [.75, 1.0], 10, "leather #6a4527")).solid(.18).scale(CM)


# ================================================================ leather clothes of the backlands and the pampa
HIDE = "leather #8a5632 rough=.78 wear=.6 dirt=.35"


def gibao(o, mat=HIDE, thread="#e0c89c", open_=.5, laces=3, hem=7.45, sleeve=.95, seed=0, label="gibao", **kw):
    """gibão of the vaqueiro and jagunço of north-east Brazil: short straight jacket of tanned deer or goat hide without a collar, rows of pale stitching, breast pockets, closed with thongs"""
    c = _jacket(o, label, mat, hem, [("neck", .6 + 1.2 * open_), (9.4, .5 + 2.4 * open_), (8.4, .5 + 4.0 * open_), (7.4, .6 + 5.0 * open_)], (2.6, 3.0, 3.6), .6, sleeve, (3.2, 3.0, 2.6), (1.02, 1.05, 1.03), 7.8, seed=seed, fabric="leather", thick=.4, **kw)
    d = tone(mat, .72)
    for e in ("neck", "front", "hem", "cuff"):
        o.trim(c, e, d, 1.1, None, 0, .16, .03)
    for e in ("front", "hem", "cuff"):
        border(o, c, e, "stitch2", thread, .085, 1.7, .9)
    for s in (1, -1):
        border(o, c, "front", "wave", thread, .10, 3.6, 1.6, 3.2, s, 4, 2)
        for a in (92, -88):                                      # seams of the sleeves
            stitches(o, c, o.on_arm(c, np.linspace(.12, sleeve - .05, 40), np.full(40, float(a)), s), stuff(thread), .6, .4, .08, .02)
        embroider(o, c, "flower", s * 10, 9.25, 9, thread, .10)
        o.pocket(c, s * 10, 8.72, 9, 8, 3.2, mat, button=None, swell=.3)
        y = np.linspace(.25, 1.35, 18) * s
        for b in (False, True):
            stitches(o, c, o.front(c, y, 9.72 + .05 * np.abs(y) if not b else np.full(18, 9.55), b), stuff(thread), .6, .4, .085, .02)
    embroider(o, c, "flower", 0, 8.95, 15, thread, .11, True)
    fa, L = along_edge(o, c, "front", 1)
    fb, _ = along_edge(o, c, "front", -1)
    for i in range(laces):
        u = 7 + i * 8.5
        if u < L - 5:
            bow(o, c, fa([u], .9)[0], fb([u], .9)[0], "leather #c9a270", seed + i, .22, 2.0, 9)
    return c


def perneiras(o, mat=HIDE, thread="#e0c89c", length=.97, wide=.45, seed=0, label="perneiras", **kw):
    """close leather leggings of the vaqueiro, over the trousers and down over the foot, with stitched seams and a belt"""
    c = trousers(o, mat, length, wide, fabric="leather", label=label, seed=seed, hem=False, ease={0: 2.2, .2: 2.4, .5: 2.0, .75: 1.6, .93: 1.4, 1: 2.6}, full=(1.02, 1.05), **kw)
    d = tone(mat, .72)
    o.trim(c, "ends", d, 1.2, None, 0, .16, .03)
    for s in (1, -1):
        for a in (78, 104):
            stitches(o, c, leg_line(o, c, .08, length - .03, a, s, 50), stuff(thread), .7, .5, .09, .02)
        patch(o, c, limb=("leg", .50, 0), side=s, w=13, h=17, mt=tone(mat, .84), seed=7 + s, stitch=stuff(thread), swell=.3)
    return c


def bib(o, mat, z=(10.0, 7.7), width=(17, 27, 20), label="bib", ease=1.2, fabric="leather", thick=.5, seed=0, shape=None, **kw):
    """stiff panel over the breast, hanging from its upper edge: base of leather breastplates and aprons. width: cm at the top, middle and lower edge. Returns a Cloth with the edges "top" and "side"."""
    zt, zb = Z(z[0]), Z(z[1])
    t = np.linspace(zt, zb, 9)
    w = np.interp(np.linspace(0, 1, 9), np.linspace(0, 1, len(width)), width) / 2 * CM
    w = w * np.array([.96, 1, 1, 1, 1, 1, 1, .97, .80]) if shape != "square" else w

    def f_side(P, old):
        f = np.maximum(np.abs(P[:, 1]) - np.interp(-P[:, 2], -t, w), zb - P[:, 2])
        return np.maximum(f, .18 - P[:, 0])
    return make(o, "top", label, mat, fabric=fabric, thick=thick, hem=zb - .5, sleeve=None, armhole=9, ease=dict(chest=ease, waist=ease + .4, hip=ease + .4), straight=.55, neck=(4, 0), full=(1.0, 1.0, 1.0), slack=(1.0, 1.0), pins=("top",),
                cuts={"side": f_side, "top": lambda P, old: P[:, 2] - zt - .10 * np.cos(P[:, 1] / max(w[0], .1) * 1.5) * 0 + .16 * np.exp(-(P[:, 1] / .35) ** 2)}, trunk_only=True, h=.13, seed=seed, **kw)


def peitoral(o, mat=HIDE, thread="#e0c89c", seed=0, label="peitoral", z=(10.05, 7.85), width=(15, 25, 21)):
    """leather breastplate (peitoral, guarda-peito) of the vaqueiro, held by a thong round the neck and one round the back, with stitched ornament"""
    c = bib(o, mat, z, width, label, seed=seed)
    o.trim(c, "side", tone(mat, .70), 1.2, None, 0, .18, .04), o.trim(c, "top", tone(mat, .70), 1.2, None, 0, .18, .04)
    border(o, c, "side", "stitch2", thread, .09, 1.8, 1.0, start=.5, end=.5)
    embroider(o, c, "flower", 0, 9.2, 13, thread, .13), embroider(o, c, "scroll", 0, 8.35, 9, thread, .11)
    zt = Z(z[0])
    for s in (1, -1):
        a = c.at(o.front(c, [s * (width[0] / 2 - 1.3) * CM], [zt - .10]), .5 * CM)[0][0]
        o.cord([a, (.75, .78 * s, 10.55), (.12, .74 * s, 11.02), (-.55, .45 * s, 10.92), (-.72, 0, 10.85)], .3, tone(mat, .8), False, label=label)
        b = c.at(o.front(c, [s * (width[1] / 2 - 1.3) * CM], [8.75]), .5 * CM)[0][0]
        o.cord([b] + [o.spot(s * k, 8.72)[0] for k in (62, 90, 120, 150, 178)], .3, tone(mat, .8), False, label=label)
    return c


def apron(o, mat="leather #6e4726 rough=.75 wear=.7 dirt=.4", hem=4.0, width=118, split=5.7, fringe_=0.0, waist=8.0, thread="#d8bd8a", seed=0, label="apron", **kw):
    """leather apron of Mexican arrieros and smiths: round the hips, split between the legs, tied at the waist and round the thighs. width: degrees round the body it covers"""
    zh, lim = Z(hem), width / 2

    def f_side(P, old):
        a = np.abs(o.angle(P))
        k = np.clip((P[:, 2] - zh) / .5, 0, 1)                   # rounded lower corners
        return (a - lim * (.80 + .20 * np.sqrt(np.clip(1 - (1 - k) ** 2, 0, 1)))) * np.pi / 180 * 1.35
    c = make(o, "skirt", label, mat, fabric="leather", thick=.4, waist=waist, hem=zh, ease=1.0, flare=2, full=(1.0, 1.05), vents=[(0, split, 2.0)] if split else (), cuts={"side": f_side}, seed=seed, **kw)
    d = tone(mat, .75)
    for e in ("side", "hem", "vent0"):
        o.trim(c, e, d, 1.0, None, 0, .15, .03)
    border(o, c, "hem", "stitch2", thread, .09, 1.8, 1.0)
    for s in (1, -1):
        embroider(o, c, "scroll", s * 8.0, zh + .95, 11, thread, .13, turn=s * 6)
        o.band("LLeg" if s > 0 else "RLeg", .27, 2.0, d, label=label)
    p, P, N = o.belt(waist, 3.0, d, .6, label=label)
    for i, l in enumerate((15, 12)):
        o.hang(38 + i * 7, Z(waist) - .06, l, 1.6, d, 1, .1, 1.0, sway=i * 2, label=label, seed=i, wave=.6)
    if fringe_:
        fringe(o, c, "side", fringe_, mats=[d], gap=.9, r=.16, seed=seed, knot=0)
    return c


def coin(r=1.6, mt="silver", eagle=True):
    """coin or silver button in cm, back on x = 0"""
    q = lathe([(0, .16), (r * .80, .16), (r * .86, .26), (r * .96, .26), (r, .12), (r, 0)][::-1], 16, mt).rot("y", 90)
    if eagle:
        q = q + lathe([(0, .34), (r * .22, .30), (r * .42, .16)][::-1], 7, mt).rot("y", 90).scale((1, 1, 1.35))
    return q


def guaiaca(o, mat="leather #5b3620 wear=.6", width=9.0, z="waist", coins=13, rastra=True, metal="silver", pouches=2, seed=0, tilt=.8, label="guaiaca"):
    """wide belt of the gaúcho with purse pockets, stitching and silver coins; rastra: buckle of a silver plate with coins on chains"""
    p, P, N = o.belt(z, width, mat, tilt, label=label, thick=.5, edge=.2)
    q, n, t, a = along(P, N, 1.05)
    W = o.weights(Part(q, lv=[], fs=[0]), smooth=0).w
    for k in (-.40, .40):
        o.layer(many(thread(.6, .085, "cotton #d9c08c"), q + a * k * width * CM, t, a, n, W), label, None, False, grow=False)
    gap = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=1).sum() / CM / max(coins + (coins % 2), 1)
    q, n, t, a = along(P, N, gap, start=.5 / max(coins, 1))
    f = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
    m = (np.abs(f) > (24 if rastra else 8))
    W = o.weights(Part(q[m], lv=[], fs=[0]), smooth=0).w
    if coins:
        o.layer(many(coin(1.45, metal), q[m] + a[m] * width * .16 * CM, n[m], -t[m], a[m], W), label, None, False, grow=False)
    for i in range(pouches):
        o.put(pouch(9.5, 8.0, 1.7, mat, 5.2, .2, button=None, seed=i).scale(CM) + coin(1.0, metal).move(2.35, 0, -4.2).scale(CM), (62, -58, 118)[i % 3], Z(z) + .22, lift=.35, label=label)
    if rastra:
        c0 = lathe([(0, .75), (1.2, .70), (1.5, .45), (2.6, .42), (2.8, .60), (3.3, .60), (3.6, .28), (3.6, 0)][::-1], 26, metal).rot("y", 90)
        parts = [c0] + [ball(.22, metal, 6).move(.6, 2.15 * math.cos(b), 2.15 * math.sin(b)) for b in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
        for s in (1, -1):
            for h, y in ((2.1, 7.3), (-.2, 8.4), (-2.5, 7.3)):
                parts.append(coin(1.35, metal).move(.35, s * y, h))
                for k in np.linspace(.12, .82, 7):
                    parts.append(ring_link(.42, .12, metal, k * 9).move(.45, s * (3.3 + (y - 1.2 - 3.3) * k), h * k))
        lay_on(o, join(parts), 0, Z(z) - .02, lift=.55, stiff=2, label=label)
    return p, P, N


def ring_link(r=.42, w=.12, mt="silver", turn=0.0):
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    return tube(np.stack([0 * a + .08 * np.sin(2 * a + turn), r * 1.25 * np.cos(a), r * .8 * np.sin(a)], 1), w, 4, mt, closed=True)


def facon(o, angle=176, z=7.95, turn=66, length=30.0, metal="silver", sheath="leather #2e1d14 wear=.5", hilt=12.5, lift=1.0, label="facon"):
    """the gaúcho's long knife in its silver-mounted sheath, stuck slantwise into the belt at the back, handle to the right hand. turn: degrees from upright"""
    l = length
    k = np.linspace(0, 1, 9)
    w = np.interp(k, [0, .7, .93, 1], [1.95, 1.5, .9, .35])
    S = [np.stack([.55 * np.cos(a) * (.4 + .6 * v / 1.95) + .55, v * np.sin(a), np.full(16, -l * t)], 1) for t, v in zip(k, w) for a in (np.linspace(0, 2 * np.pi, 16, endpoint=False),)]
    b = loft(S, sheath)
    b = b if volume_sign(b) > 0 else b.flip()
    rg = lambda z0, z1, g=1.12: _sleeve([(z0, np.interp(-z0 / l, k, w) * g), ((z0 + z1) / 2, np.interp(-(z0 + z1) / 2 / l, k, w) * g * 1.04), (z1, np.interp(-z1 / l, k, w) * g)], metal)
    q = [b, rg(.2, -5.5), rg(-l * .74, -l * 1.0, 1.16), ball(.55, metal, 8).move(.55, 0, -l - .3), box(.9, 1.0, 2.6, metal, .2).move(1.35, 0, -2.4)]
    q += [box(1.5, 5.2, .7, metal, .25).move(.55, 0, .65), lathe([(0, 0), (.95, .1), (1.05, 1.2), (.80, 3.0), (.98, hilt * .55), (1.20, hilt * .86), (1.05, hilt), (0, hilt + .3)], 14, metal).scale((.78, 1.12, 1)).move(.55, 0, .9)]
    q += [tube(np.stack([.55 + .86 * np.cos(a), 1.16 * np.sin(a), np.full(16, 1.6 + i * 1.5)], 1), .12, 4, "gold", closed=True) for i in range(6) for a in (np.linspace(0, 2 * np.pi, 16, endpoint=False),)]
    return o.put(join(q).move(0, 0, 2).scale(CM), angle, z, turn=turn, lift=lift, label=label)


def _sleeve(R, mt):
    """metal mount round a flat sheath: [(z, half width), ...]"""
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    g = grid(np.array([np.stack([(.55 * (.4 + .6 * v / 1.95) + .10) * np.cos(a) + .55, v * np.sin(a), np.full(16, z)], 1) for z, v in R]), wrap=True, mat=mt, caps=True)
    return g if volume_sign(g) > 0 else g.flip()


# ================================================================ neck, breast and faith
def kerchief(o, mat=None, knot=6, r=1.2, ends=(9, 7), back=15, seed=0, label="kerchief"):
    """kerchief round the neck (paliacate by default), knotted at the angle knot; back: cm of the corner hanging behind (0: none)"""
    m = stuff(mat or woven("paliacate"), "cotton", dirt=.35)
    if back:
        o.hang(180, 10.62, back, 21, m, 2, .5, .08, label=label, seed=seed, wave=.5, lift=.4)
    a = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    o.bundle(np.stack([.10 + .64 * np.cos(a), .64 * np.sin(a), 10.80 - .24 * np.cos(a)], 1), m, r, folds=4, closed=True, label=label, seed=seed, flat=.75)
    if knot is not None:
        o.knot(knot, 10.44, 3.6, m, label=label, seed=seed)
        for i, l in enumerate(ends):
            o.hang(knot + (i * 2 - 1) * 9, 10.38, l, 4.6, m, 2, .5, 1.6, sway=(i * 2 - 1) * 1.6, label=label, seed=seed + i)


def necklace(o, drop=20, r=.13, mt="leather #2c1c12", beads=None, label="necklace", gap=1.0, side=0.0):
    """cord (or string of beads: list of materials) round the neck that hangs drop cm down the breast; returns its lowest point (y cm, height)"""
    z = 10.55 - drop * CM
    P = [(-.62, 0, 10.92), (-.40, .52, 10.98), (.12, .70, 10.94), (.72, .55 + .1 * side, 10.45), (*o.spot(14 + side * 6, (10.4 + z) / 2 + .1)[0],), (*o.spot(side * 6, z)[0],), (*o.spot(-14 + side * 6, (10.4 + z) / 2 + .1)[0],), (.72, -.55 + .1 * side, 10.45), (.12, -.70, 10.94), (-.40, -.52, 10.98)]
    if beads:
        o.beads(P, r, beads[0], gap, True, label, mats=beads)
    else:
        o.cord(P, r, mt, False, closed=True, label=label)
    return o.spot(side * 6, z)[0][1] / CM, z


def crucifix(o, drop=20, size=7.0, mt="oak", figure="brass", cord="leather #2c1c12", rosary=False, label="crucifix"):
    """cross on the breast, on a cord or a rosary of beads (Cristeros, Hidalgo's insurgents, Canudos)"""
    y, z = necklace(o, drop, .24 if rosary else .12, cord, ["ebony", "ebony", "ebony", "ebony", "silver"] if rosary else None, label)
    s = size
    b = lambda w, h: box(.55, w, h, mt, .09)
    q = b(s * .16, s).move(.3, 0, -s * .5) + b(s * .62, s * .16).move(.3, 0, -s * .32) + ring_link(.35, .1, figure).move(.3, 0, .25)
    if figure:
        q = q + tube([(.72, 0, -s * .33), (.85, .03 * s, -s * .52), (.72, 0, -s * .78)], [s * .055, s * .045, s * .03], 6, figure) + tube([(.65, -s * .25, -s * .25), (.72, 0, -s * .33), (.65, s * .25, -s * .25)], s * .024, 5, figure) + ball(s * .05, figure, 8).move(.85, 0, -s * .24)
    return lay_on(o, q, y, z, lift=.15, stiff=2, label=label)


def holy_picture(o, c, what="guadalupe", y=8, z=9.3, w=8, back=False, turn=4, edge="red", **kw):
    """printed picture or scapular sewn on a coat, shirt or hat: guadalupe, or any mark of kit/textile.py. y: cm to his left"""
    from . import textile
    p = textile.patch(o, c, what, y, z, w, back, turn, base="cotton", label="holy", dirt=.35, wear=.35, **kw)
    return p


def amulets(o, n=3, drop=17, mt="leather #6a4024 wear=.7", seed=0, label="amulets"):
    """little leather bags with prayers (patuás) on cords round the neck"""
    q = RNG(seed)
    for i in range(n):
        y, z = necklace(o, drop + i * 5.0, .11, "leather #20140d", None, label, side=(i - (n - 1) / 2) * 1.4)
        w = q.uniform(3.2, 4.4)
        b = pouch(w, w * 1.15, 1.0, tone(mt, q.uniform(.7, 1.2)), low=.12, rim=False, seed=seed + i)
        k = np.linspace(-.38, .38, 5) * w
        s = many(thread(.6, .08, "cotton #d9c8a0").scale(1 / CM), np.concatenate([np.stack([0 * k + 1.02, k, 0 * k - .7], 1), np.stack([0 * k + 1.02, k, 0 * k - w * 1.0], 1)]), *(np.repeat(np.array([e], float), 10, 0) for e in ((0, 1, 0), (0, 0, 1), (1, 0, 0))))
        lay_on(o, b + s, y, z, lift=.15, stiff=2, label=label)


def _sheet(P, t=.14, mt="silver", bevel=.04, engrave=None):
    """silver plate cut from an outline (y, z) in cm, back on x = 0, with an engraved line inside its edge"""
    g = globals()["plate"](P, t, mt, bevel=bevel, plane="yz").move(t / 2, 0, 0)
    if engrave:
        o = np.array(P, float)
        c = o.mean(0)
        q = c + (o - c) * engrave
        g = g + tube(np.c_[np.full(len(q), t), q], .055, 4, tone_metal(mt), closed=True)
    return g


def tone_metal(mt):
    return "iron #4a4743" if mt.startswith("silver") else mt


def trapelakucha(o, z=10.0, y=0.0, mt="silver", size=1.0, chains=3, label="silver"):
    """great breast ornament of Mapuche women and rich longkos: upper plate with two birds, three chains of flat links, lower plate with hanging crosses"""
    bird = [(0, 2.0), (.5, 1.0), (1.3, 1.3), (2.0, 2.6), (3.0, 3.1), (4.1, 2.5), (3.3, 2.0), (3.0, 1.2), (4.2, .4), (4.8, -1.4), (3.4, -.8), (2.6, -2.2)]
    up = bird + [(-y_, z_) for y_, z_ in bird[::-1] if y_ > 0]
    q = [_sheet(up, .16, mt, engrave=.72), lathe([(0, .5), (.45, .35), (.5, 0)][::-1], 12, mt).rot("y", 90).move(.16, 0, -.2)]
    n, zz = 5, -2.2
    for k in np.linspace(-1, 1, chains):
        for i in range(n):
            z0 = zz - .55 - i * 2.75
            w = .85
            q += [_sheet([(k * 2.1 - w, z0 - 2.0), (k * 2.1 + w, z0 - 2.0), (k * 2.1 + w * .8, z0 - 1.0), (k * 2.1 + w, z0), (k * 2.1 - w, z0), (k * 2.1 - w * .8, z0 - 1.0)], .10, mt, .03), ring_link(.34, .09, mt, i).rot("x", 90).move(.12, k * 2.1, z0 + .36)]
    b = zz - .55 - n * 2.75
    q += [ring_link(.34, .09, mt).rot("x", 90).move(.12, k * 2.1, b + .36) for k in np.linspace(-1, 1, chains)]
    q.append(_sheet([(-3.2, b), (3.2, b), (4.6, b - 3.6), (3.2, b - 4.4), (1.6, b - 3.9), (0, b - 4.8), (-1.6, b - 3.9), (-3.2, b - 4.4), (-4.6, b - 3.6)], .16, mt, engrave=.78))
    for k in np.linspace(-3.8, 3.8, 5):
        zc = b - 4.4
        q += [ring_link(.3, .08, mt).rot("x", 90).move(.1, k, zc - .1)] + [_sheet([(k - .28, zc - 2.7), (k + .28, zc - 2.7), (k + .28, zc - 1.55), (k + .85, zc - 1.55), (k + .85, zc - 1.0), (k + .28, zc - 1.0), (k + .28, zc - .45), (k - .28, zc - .45), (k - .28, zc - 1.0), (k - .85, zc - 1.0), (k - .85, zc - 1.55), (k - .28, zc - 1.55)], .09, mt, .02)]
    return lay_on(o, join(q).scale(size), y, z, lift=.18, stiff=2, label=label)


def sukill(o, z=9.9, y=0.0, mt="silver", rows=9, size=1.0, label="silver"):
    """long breast band of the Mapuche: silver tubes and beads on two leather thongs, a round plate with coins at the end"""
    q = []
    for i in range(rows):
        zc = -1.0 - i * 1.9
        for k in (-1.25, 1.25):
            q.append(cyl(.42, 1.35, 8, mt).move(.42, k, zc))
        q.append(cyl(.30, 2.2, 6, mt, axis="y").move(.36, 0, zc + .95 if i else zc + .9))
    b = -1.0 - rows * 1.9
    q += [tube([(.3, k, .6), (.3, k, b)], .16, 4, "leather #2a1a12") for k in (-1.25, 1.25)]
    q.append(lathe([(0, .55), (.9, .42), (1.2, .22), (2.9, .20), (3.2, .34), (3.5, .18), (3.5, 0)][::-1], 24, mt).rot("y", 90).move(0, 0, b - 2.6))
    for a in np.linspace(-150, -30, 5):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        q += [ring_link(.28, .08, mt).move(.15, c * 3.7, b - 2.6 + s * 3.7), coin(.85, mt, False).move(.05, c * 4.9, b - 2.6 + s * 4.9)]
    return lay_on(o, join(q).scale(size), y, z, lift=.16, stiff=2, label=label)


PATTERNS = {k[2:]: f for k, f in list(globals().items()) if k.startswith("w_")}


# ================================================================ whole men by name
SETS = {}


def dress(names_, who, body="average", fights="musket", hat=None, shoes="bare", weapon=(), hint=""):
    """registers a set: names "a | b", people, build, how he fights, hat (name, options), shoes (name or (name, colour)), weapons [(name, hand)]"""
    def deco(fn):
        for i, n in enumerate(x.strip() for x in names_.split("|")):
            SETS[n] = dict(fn=fn, who=who, body=body, fights=fights, hat=hat, shoes=shoes, weapon=weapon, hint=hint, alias=i > 0)
        return fn
    return deco


def pick(seed, *options):
    return options[seed % len(options)]


STRAW = ("straw hat", {})
WHITES = ("#ddd6c4", "#d2c8b0", "#e2dccb", "#c8bda2")


# ---------------------------------------------------------------- Mexico
@dress("arriero | muleteer", "mexican", "wiry", "staff", ("felt hat", dict(color="#2a2420")), "huarache", [("bullwhip", "R")], "wide felt or straw hat, huaraches or bare feet; whip, machete; sarape: shoulder, poncho or None")
def s_arriero(o, seed=0, sarape="shoulder", breeches="suede #6a4426", **kw):
    t = slit_trousers(o, breeches, length=.60, open_at=.38, under_length=.78, wide=.55, buttons="brass", seed=seed)[0]
    c = shirt(o, pick(seed, *WHITES), sleeve="rolled", open_=9, tuck=True, seed=seed, patches=1)
    sash(o, pick(seed, "crimson", "indigo", "green"), 9, ends=(30, 22), seed=seed)
    apron(o, seed=seed)
    kerchief(o, seed=seed)
    m = woven("jorongo", **pick(seed, dict(), dict(ground="indigo", second="rust"), dict(ground="walnut", accent="orange")))
    s = over_shoulder(o, m, seed=seed) if sarape == "shoulder" else poncho(o, woven("stripes", spec="ochre 1.6 black 1.0 ochre .6 umber 2.4"), hem="seat", arm=.5, fringe_=5, seed=seed) if sarape else None
    return dict(trousers=t, shirt=c, sarape=s)


@dress("soldado de cuera | dragon de cuera | presidial", "mexican", "average", "musket", ("round hat", dict(color="black", trim="#8c2b22")), ("riding boot", "#3a2417"), [("escopeta", "R"), ("adarga", "L")], "black round hat with red ribbon and white plume; boots or leather leggings with spurs; escopeta, cuera_lance, adarga or cuera_shield, espada_ancha; a rider or on foot")
def s_cuera(o, seed=0, hem=4.7, coat="#26324e", facing="#8c2b22", **kw):
    t = trousers(o, "broadcloth " + coat, .60, .55, label="breeches", seed=seed)
    j = coatee(o, coat, facing, tails=False, rag=0, holes=0, missing=0, open_=.05, straps=False, patches=0, seed=seed)
    c = cuera(o, hem=hem, seed=seed, **kw)
    o.neckcloth(mat="cotton #17161a")
    p, P, N = o.sling(1, -85, 6.85, 7.0, "suede #cfa86a", label="bandolier")
    for q in (-2.6, 2.6):
        stitches_strap(o, P, N, q, "#8c2b22")
    o.belt("waist", 5.0, "leather #4a2c1a wear=.5"), frame_buckle(o, 0, Z("waist"), 5, 6, "iron")
    return dict(breeches=t, jacket=j, cuera=c)


@dress("tlaxcalan | ichcahuipilli warrior", "mexican", "strong", "sword_shield", ("tlaxcala", {}), "huarache", [("macuahuitl", "R"), ("chimalli", "L")], "twisted red and white band with heron feathers; macuahuitl or steel sword, chimalli; barefoot or cactli; the ally of Cortes; a tilma knotted on the right shoulder")
def s_tlaxcalan(o, seed=0, tilma=True, border="red", **kw):
    l = loincloth(o, band=pick(seed, "red", "indigo"), seed=seed)
    c = escaupil(o, "#ddd2b4", pick(seed, "bars", "diamond"), "hip" if seed % 2 else 6.55, None, border, seed=seed, **kw)
    t = cloak(o, "cotton #d8ccaa", hem="knee", side=112, at=-62, border=border, seed=seed) if tilma else None
    for b in ("LArm", "RArm"):
        o.band(b, .30, 2.4, "leather #8a2f22"), tassel_ring(o, b, .90, 5, (border,), seed=seed)
    for b in ("LLeg", "RLeg"):
        tassel_ring(o, b, .57, 6, (border, "cream"), seed=seed)
    return dict(loincloth=l, armour=c, tilma=t)


@dress("feather warrior | tlahuiztli", "mexican", "strong", "sword_shield", ("tlaxcala", {}), "huarache", [("macuahuitl", "R"), ("chimalli", "L")], "captain in a feather suit; device or banner on the back, chimalli")
def s_feathers(o, seed=0, **kw):
    a, b, m = pick(seed, ("#b8362a", "#e6dcc4", "wrists"), ("#e2d8be", "#b8362a", "wrists"), ("#c9992e", "#2a2420", "spots"), ("#2f6a5a", "#e6dcc4", "half"))
    t, l = feather_suit(o, **{**dict(color=a, second=b, bands=m, seed=seed), **kw})
    c = loincloth(o, "white", band="crimson", seed=seed)
    return dict(suit=t, legs=l, loincloth=c)


@dress("insurgent | insurgent of hidalgo", "mexican", "lean", "sword", STRAW, "bare", [("machete", "R")], "straw hat with a picture of Guadalupe, bare head with a kerchief; machete, sling, lance, club, taken musket; the banner of Guadalupe: textile.flag('guadalupe_banner')")
def s_insurgent(o, seed=0, blanket=True, **kw):
    c = shirt(o, pick(seed, *WHITES), sleeve=pick(seed, "rolled", "torn", "long"), open_=pick(seed, 18, 10, 24), rag=pick(seed, 0, 6, 4), patches=2, holes=pick(seed, 0, .3, .2), hem="hip", tuck=seed % 3 == 0, seed=seed)
    t = trousers(o, pick(seed, "#6b5638", "#cfc4a8", "#5a4632"), length=pick(seed, .62, .82, .56), rag=6, holes=.3, patches=2, seed=seed)
    sash(o, pick(seed, "#6d2a22", "indigo", "ochre"), 7, seed=seed)
    b = over_shoulder(o, woven("jorongo", **pick(seed, dict(), dict(ground="ash", bands="umber"), dict(ground="indigo"))), side=pick(seed, 1, -1), seed=seed) if blanket else None
    crucifix(o, 14, 4.5, rosary=True)
    return dict(shirt=c, trousers=t, blanket=b)


@dress("chinaco | guerrillero of juarez", "mexican", "average", "lancer", ("sombrero", dict(color="#8a7a5c")), ("riding boot", "#4a2c1a"), [("lance", "R")], "wide low hat with silver cord; lance with red pennant, carbine, sabre; the red shirt was the sign of the chinacos; a rider")
def s_chinaco(o, seed=0, sarape=False, **kw):
    a, b, s_ = pick(seed, ("suede #6b4526", "suede #4a2f1e", "green"), ("wool #24304a", "suede #6b4526", "crimson"), ("#2b2420", "wool #2b2420", "crimson"))
    c = shirt(o, pick(seed, "#8a2a22", "white", "#8a2a22"), open_=5, tuck=True, under=True, seed=seed)
    t = slit_trousers(o, b, trim="silver", open_at=.34, seed=seed)[0]
    sash(o, s_, 10, ends=(34, 27), seed=seed)
    j = chaqueta(o, a, "chinaco", seed=seed, **kw)
    kerchief(o, pick(seed, "crimson", "yellow", None), seed=seed)
    if sarape:
        blanket_roll(o, woven("saltillo"))
    return dict(shirt=c, trousers=t, jacket=j)


@dress("charro | rural", "mexican", "average", "rider", ("charro hat", dict(color="#8d8a84")), "ankle boot", [("winchester carbine", "R")], "grey felt sombrero with silver; pistol belt, carbine, sabre: the Rurales of Porfirio Diaz (grey suit, red tie) and officers of the Revolution")
def s_charro(o, seed=0, belts=0, **kw):
    a = pick(seed, "wool #8d8a84", "wool #1f1c1e", "suede #7a5230")
    c = shirt(o, "white", tuck=True, under=True, seed=seed)
    t = trousers(o, a, .985, .42, fabric="broadcloth", seed=seed, ease={0: 1.8, .3: 1.8, .6: 1.6, .85: 1.8, 1: 3.2})
    for s in (1, -1):
        o.buttons(t, leg_line(o, t, .10, .93, 92, s, 22), "silver", .85, .12, "dome")
        for q in (-1, 1):
            braid_on(o, t, leg_line(o, t, .08, .95, 92 + q * 13, s, 40), "silver", .16)
    j = chaqueta(o, a, "charro", seed=seed, **kw)
    kerchief(o, pick(seed, "crimson", "crimson", "black"), r=.9, back=0, ends=(11, 10), seed=seed)
    if belts:
        cartridge_belts(o, belts, seed=seed)
    return dict(shirt=c, trousers=t, jacket=j)


@dress("zapatista", "mexican", "lean", "rifle", ("sombrero straw", {}), "huarache", [("winchester 1894", "R"), ], "huge straw sombrero, picture of Guadalupe on it; Mauser 1893/1895 or Winchester 30-30, machete; huaraches; banner textile.flag('zapata')")
def s_zapatista(o, seed=0, sarape=None, cross=2, coat=False, **kw):
    t = calzon(o, pick(seed, *WHITES), patches=seed % 3, seed=seed)
    c = shirt(o, pick(seed + 1, *WHITES), open_=pick(seed, 0, 5, 3), sleeve=pick(seed, "long", "long", "rolled"), seed=seed)
    j = chaqueta(o, "wool #3a342e", "plain", embroidery=0, buttons="horn", seed=seed) if coat else None
    sash(o, pick(seed, "wine", "indigo", "crimson"), 9, seed=seed)
    kerchief(o, pick(seed, None, "wine", "#4a4a52"), seed=seed)
    if sarape:
        over_shoulder(o, woven("saltillo") if sarape is True else sarape, seed=seed)
    cartridge_belts(o, cross, seed=seed, **kw)
    return dict(trousers=t, shirt=c, jacket=j)


@dress("cristero", "mexican", "average", "rifle", STRAW, "huarache", [("winchester 1894", "R")], "straw or felt hat with a cross or the Virgin; Winchester or Mauser, pistol; flag textile.flag('cristero'); seed 1: a farmer in white")
def s_cristero(o, seed=0, picture=True, cross=1, **kw):
    white = seed % 2
    t = calzon(o, seed=seed) if white else trousers(o, pick(seed // 2, "wool #4a4238", "#5a5a5e"), .97, .9, fly=True, pockets=True, seed=seed)
    c = shirt(o, pick(seed, "white", "#cbc0a6"), open_=3, tuck=not white, under=not white, seed=seed)
    j = None if white else saco(o, pick(seed // 2, "#3e362e", "#5a4a38"), seed=seed)
    kerchief(o, pick(seed, "black", None), seed=seed)
    if picture:
        holy_picture(o, j or c, y=9, z=9.35, w=8)
    cartridge_belts(o, cross, seed=seed, **kw)
    crucifix(o, 21, 7.5, rosary=bool(white))
    return dict(trousers=t, shirt=c, jacket=j)


# ---------------------------------------------------------------- Gran Colombia
@dress("baquiano | llanos guide", "colombian", "wiry", "staff", ("llanero_straw", {}), "bare", [("machete", "R")], "straw hat with a tall crown, bare feet; machete, lance, gourd; ruana over the shoulder or worn")
def s_baquiano(o, seed=0, worn=False, **kw):
    t = trousers(o, pick(seed, "#a5402c", "#ddd6c4", "#5a6a80"), length=pick(seed, .44, .74, .60), wide=1.2, roll=pick(seed, 3, 5, 5), seed=seed)
    c = shirt(o, pick(seed, *WHITES), sleeve="rolled", open_=14, seed=seed, hem="hip")
    r = ruana(o, seed=seed, **kw) if worn else over_shoulder(o, woven("ruana", ground=pick(seed, "ash", "walnut", "umber")), side=1, front=6.6, back=5.6, fringe_=0, seed=seed)
    bag(o, -84, 7.1, 20, 20, 5, "canvas #b9a682 dirt=.5", "canvas #b9a682", cm=3, seed=seed)
    return dict(trousers=t, shirt=c, ruana=r)


@dress("comunero", "colombian", "average", "musket", ("corrosca", {}), "bare", [("escopeta", "R")], "farmers and weavers of Socorro, 1781: straw or felt hat, bare feet or espadrilles; escopeta, lance, machete, stones and sling")
def s_comunero(o, seed=0, cloak_="ruana", **kw):
    t = trousers(o, pick(seed, "#6a5a42", "#8a7a5c", "#4a4a52"), length=.58, wide=1.0, patches=1, seed=seed, tie=None)
    c = shirt(o, pick(seed, "#d8c890", "#ddd6c4", "#c8bda2"), open_=20, sleeve="rolled", seed=seed, tuck=True)
    sash(o, pick(seed, "crimson", "indigo", "ochre"), 8, seed=seed)
    r = ruana(o, woven("ruana", ground=pick(seed, "umber", "grey", "indigo"), line="cream"), seed=seed, **kw) if cloak_ == "ruana" else over_shoulder(o, woven("ruana"), seed=seed) if cloak_ else None
    return dict(trousers=t, shirt=c, ruana=r)


@dress("vencedor of boyaca | patriot infantry", "colombian", "lean", "line", ("llanero_straw", {}), "bare", [("brown bess", "R")], "straw hat with a tricolour cockade or an old shako; bare feet or espadrilles; musket with bayonet, cartridge box on a white belt")
def s_vencedor(o, seed=0, coat=None, facing=None, **kw):
    a, f = pick(seed, ("#2a3a5e", "#9b2a22"), ("#33405a", "#b8a05a"), ("#7a2a24", "#2a3a5e"))
    t = trousers(o, pick(seed, "#ddd6c4", "#b9ad92", "#8a7f6a"), length=pick(seed, .84, .74, .93), rag=pick(seed, 5, 7, 4), holes=.25, patches=2, seed=seed)
    c = shirt(o, "#c8bda2", open_=22, rag=0, tuck=True, sleeve=None, collar="none", seed=seed) if seed % 2 else None
    j = coatee(o, coat or a, facing or f, open_=pick(seed, .55, 1, .3), seed=seed, **kw)
    o.sling(1, -85, 6.9, 5.5, "leather #cfc6ae wear=.6 dirt=.5")
    return dict(trousers=t, shirt=c, coat=j)


@dress("lancer of boyaca | foot lancer", "colombian", "strong", "spear", ("llanero_straw", {}), "bare", [("llanero_lance", "R")], "foot soldier with a long palm-wood lance (llanero_lance or rejon); straw hat, bare feet")
def s_lanza(o, seed=0, **kw):
    t = trousers(o, pick(seed, "#ddd6c4", "#8a7f6a"), length=.62, rag=5, wide=1.1, patches=1, seed=seed)
    j = coatee(o, pick(seed, "#33405a", "#6a2a24"), pick(seed, "#9b2a22", "#cbb35a"), open_=1, tails=False, rag=6, holes=.4, sleeve=.62, missing=.6, seed=seed, **kw)
    blanket_roll(o, "wool #6a5a48", side=-1)
    return dict(trousers=t, coat=j)


@dress("llanero | llanero of paez", "llanero", "wiry", "lancer", ("llanero_hat", {}), "bare", [("llanero_lance", "R")], "bare feet with the big toe in the stirrup; hat with a tall crown or bare head; llanero_lance; a rider")
def s_llanero(o, seed=0, top=None, **kw):
    t = trousers(o, pick(seed, "#ddd6c4", "#c8bda2"), length=.64, wide=1.35, points=9, slits=(.50, .64), slit_gap=6, seed=seed)
    kind = top if top is not None else pick(seed, "shirt", "bare", "coat")
    c = shirt(o, pick(seed, *WHITES), open_=20, sleeve="rolled", vents=True, seed=seed) if kind == "shirt" else coatee(o, open_=1, tails=False, rag=6, sleeve=.60, seed=seed) if kind == "coat" else None
    sash(o, pick(seed, "crimson", "indigo", "ochre"), 8, seed=seed)
    b = blanket_roll(o, woven("jorongo", ground="indigo", bands="cream")) if seed % 2 else None
    return dict(trousers=t, shirt=c, roll=b)


@dress("machetero", "colombian", "average", "sword", ("felt hat", dict(color="#d2c8b0")), "espadrille", [("machete", "R")], "farmers of the War of a Thousand Days, 1899-1902: white or black hat with a red (liberal) or blue (conservative) ribbon; machete, Remington or Gras rifle; alpargatas or bare feet")
def s_machetero(o, seed=0, party="crimson", worn=None, **kw):
    t = trousers(o, pick(seed, "wool #4a4a4e", "#6a5a42", "#7a7468"), length=.93, wide=.95, roll=pick(seed, 0, 5, 3), fly=True, seed=seed)
    c = shirt(o, pick(seed, "#ddd6c4", woven("check", ground="cream", line="blue"), "#c8bda2"), open_=4, tuck=True, sleeve="long" if (worn or seed % 3 != 2) else "rolled", ease=.8, under=(worn or pick(seed, "ruana", "saco", "shoulder")) == "saco", seed=seed)
    k = worn or pick(seed, "ruana", "saco", "shoulder")
    r = ruana(o, woven("ruana", ground=pick(seed, "umber", "grey")), hem="hip", seed=seed) if k == "ruana" else saco(o, "#4a4540", open_=1, seed=seed) if k == "saco" else over_shoulder(o, woven("ruana", ground="umber"), seed=seed)
    o.belt("waist", 4.5, "leather #3a2417 wear=.6"), frame_buckle(o, 0, Z("waist"), 4.4, 5.4)
    kerchief(o, party, seed=seed)
    return dict(trousers=t, shirt=c, over=r)


@dress("chulavita | guerrilla of the llanos", "colombian", "average", "rifle", ("felt hat", dict(color="#3a3430")), "ankle boot", [("winchester 1894", "R")], "felt hat; Mauser, shotgun or carbine; boots or alpargatas; 1948-1953")
def s_chulavita(o, seed=0, worn="ruana", **kw):
    t = trousers(o, pick(seed, "#5a5a4a", "#6a5f4a", "wool #4a4642"), length=.96, wide=.95, fly=True, pockets=True, roll=2 if seed % 2 else 0, seed=seed)
    c = shirt(o, pick(seed, "#a89f86", woven("check", ground="ash", line="wine"), "#7d8068"), open_=3, tuck=True, ease=.8, under=worn not in ("ruana", None), seed=seed)
    o.belt("waist", 4.2, "leather #2e1d14 wear=.5"), frame_buckle(o, 0, Z("waist"), 4.4, 5)
    r = ruana(o, woven("ruana", ground=pick(seed, "umber", "walnut", "grey"), line="ash", check=seed % 2), seed=seed, **kw) if worn == "ruana" else saco(o, "#4a4540", seed=seed) if worn else None
    cartridge_belts(o, 1, False, seed=seed)
    return dict(trousers=t, shirt=c, ruana=r)


@dress("boga | river pole man", "pardo", "strong", "pike", STRAW, "bare", [("staff", "R")], "crew of the champan on the Magdalena: bare chest, straw hat, long pole; also raft and dugout crews")
def s_boga(o, seed=0, **kw):
    t = trousers(o, pick(seed, "#c8bda2", "#7a7f88", "#a5583a"), length=.46, wide=1.3, rag=4 if seed % 2 else 0, roll=0 if seed % 2 else 4, seed=seed)
    sash(o, pick(seed, "crimson", "indigo"), 7, knot=-60, ends=(16, 12), seed=seed)
    kerchief(o, pick(seed, "crimson", "yellow"), seed=seed)
    return dict(trousers=t)


# ---------------------------------------------------------------- Peru
@dress("chasqui | inca runner", "quechua", "lean", "sling", ("chasqui", {}), "leather sandal", [("sling", "R")], "white feather ball on the head; shell trumpet conch(), quipu(), sling or star_mace; sandals")
def s_chasqui(o, seed=0, **kw):
    c = uncu(o, pick(seed, "band", "plain", "key"), hem=4.3, belt=True, seed=seed, **kw)
    t = cloak(o, pick(seed, "wool #c9b88c", "wool #7a4a2c"), hem=4.9, at=-62, border=pick(seed, "crimson", "yellow"), seed=seed)
    chuspa(o, seed=seed)
    for b in ("LLeg", "RLeg"):
        tassel_ring(o, b, .57, 6, ("red", "yellow"), seed=seed)
    o.put(quipu(12, 24, seed), 66, 7.75, lift=1.0, label="quipu")
    return dict(uncu=c, cloak=t)


@dress("inca halberdier | inca guard", "quechua", "strong", "spear", ("inca_helmet", {}), "leather sandal", [("inca_halberd", "R")], "helmet with feather crest or inca_crown; inca_halberd, star_mace, square shield; sandals; red fringes below knee and shoulder")
def s_inca(o, seed=0, kind="chess", cape_=True, **kw):
    c = uncu(o, kind, seed=seed, **kw)
    woven_belt(o, seed=seed)
    t = cloak(o, pick(seed, "wool #8f211f", "wool #c9a13c", "wool #1f2b4a"), hem="calf", side=112, at=-60, border=pick(seed, "yellow", "crimson", "yellow"), seed=seed) if cape_ else None
    for b in ("LLeg", "RLeg", "LArm", "RArm"):
        tassel_ring(o, b, .56 if "Leg" in b else .26, 8 if "Leg" in b else 6, ("crimson",), seed=seed)
    return dict(uncu=c, cloak=t)


@dress("rebel of tupac amaru | tupac amaru", "quechua", "average", "musket", ("montera", {}), "leather sandal", [("escopeta", "R")], "montera or black felt hat, long hair; stolen musket, sling, lance; sandals or bare feet; 1780")
def s_tupac(o, seed=0, worn="poncho", **kw):
    t = slit_trousers(o, pick(seed, "wool #2c2622", "wool #24304a"), length=.55, open_at=.36, under_length=.68, buttons=None, wide=.46, under_wide=.85, fabric="wool", seed=seed)[0]
    c = shirt(o, "#c8bda2", sleeve="long", ease=.7, seed=seed, hem="hip")
    woven_belt(o, seed=seed)
    p = uncu(o, "plain", hem=5.0, red=pick(seed, "walnut", "umber"), gold="yellow", seed=seed) if worn == "uncu" else poncho(o, woven("andes", ground=pick(seed, "umber", "walnut", "indigo"), band=pick(seed, "red", "ochre", "crimson"), seed=seed), hem="hip", arm=.46, fringe_=3, seed=seed, **kw)
    chuspa(o, ground=pick(seed, "crimson", "indigo"), seed=seed)
    return dict(breeches=t, shirt=c, poncho=p)


@dress("montonero | montonero of the sierra", "peruvian-mestizo", "average", "lancer", ("montonero_hat", {}), "ankle boot", [("rejon", "R")], "straw or felt hat over a kerchief; lance, sabre, carbine; spurs; 1820-1840 as Pancho Fierro painted them; rider or on foot")
def s_montonero(o, seed=0, **kw):
    t = trousers(o, pick(seed, "#ddd6c4", "wool #4a4a52", "wool #5a4632"), length=.94, wide=1.2, seed=seed)
    c = shirt(o, "white", ease=.75, seed=seed, hem="hip")
    sash(o, pick(seed, "crimson", "green", "indigo"), 8, seed=seed)
    p = poncho(o, pick(seed, woven("stripes", spec="crimson 3.4 cream 1.0 indigo 2.2 cream 1.0 crimson 3.4 yellow .8"), woven("andes", ground="indigo", band="ochre"), woven("stripes", spec="umber 3 ash 1 umber 3 rust 1.6")), hem="hip", arm=.55, fringe_=4, seed=seed, **kw)
    kerchief(o, pick(seed, "yellow", "crimson", None), seed=seed)
    return dict(trousers=t, shirt=c, poncho=p)


@dress("brena fighter | montonero of caceres", "quechua", "wiry", "musket", ("andean_hat", {}), "leather sandal", [("rejon", "R")], "round felt hat or chullo; rejon, sling, captured Comblain or Gras (remington rolling block); ojotas or bare feet; 1881-1883; high Andes")
def s_brena(o, seed=0, load=.8, **kw):
    t = slit_trousers(o, pick(seed, "wool #2c2622", "wool #3a342e"), length=.57, open_at=.37, under_length=.70, buttons=None, wide=.48, under_wide=.85, fabric="wool", seed=seed)[0]
    c = shirt(o, "#b9ad92", ease=.7, seed=seed, hem="hip")
    p = poncho(o, woven("andes", ground=pick(seed, "walnut", "#6a5a4a", "wine"), band=pick(seed, "red", "crimson", "yellow"), second=pick(seed, "green", "indigo", "teal"), bands=2 + seed % 2, seed=seed), hem="hip", arm=.42, fringe_=3, seed=seed, **kw)
    if load:
        lliclla(o, side=pick(seed, -1, 1), load=load, seed=seed)
    cartridge_belts(o, 0, seed=seed) if seed % 2 else woven_belt(o, seed=seed)
    return dict(breeches=t, shirt=c, poncho=p)


@dress("ronda campesina | rondero", "quechua", "average", "staff", STRAW, "tyre sandal", [("bullwhip", "R")], "big white Cajamarca straw hat; whip (chicote), torch or lamp, staff; tyre sandals; from 1976")
def s_ronda(o, seed=0, **kw):
    t = trousers(o, pick(seed, "wool #3a3a3e", "#5a4a3a", "wool #4a4e5a"), length=.93, wide=.85, fly=True, pockets=True, roll=2, seed=seed)
    c = shirt(o, pick(seed, woven("check", ground="ash", line="wine"), "#8a9aa8", "#a89f86"), tuck=True, open_=2, ease=.75, seed=seed)
    o.belt("waist", 3.8, "leather #2e1d14 wear=.5"), frame_buckle(o, 0, Z("waist"), 4, 4.6)
    p = poncho(o, woven("stripes", **pick(seed, dict(spec="walnut 9 cream .5 walnut 1 cream .5"), dict(spec="wine 8 black .6 wine 1 black .6"), dict(spec="umber 7 ash .6 umber 2 ash .6"))), hem="hip", arm=.55, fringe_=0, binding=pick(seed, "umber", "black"), seed=seed, **kw)
    return dict(trousers=t, shirt=c, poncho=p)


@dress("reserve of miraflores | lima reservist", "peruvian-mestizo", "average", "rifle", ("bowler", {}), "ankle boot", [("remington rolling block", "R")], "clerks and students of Lima in the redoubts, January 1881: bowler, straw hat or kepi; Peabody or Remington, belt with cartridge box")
def s_miraflores(o, seed=0, **kw):
    t = trousers(o, pick(seed, "wool #4a4a50", "wool #6a6458", "wool #2c2c32"), length=.985, wide=.7, seed=seed)
    c = shirt(o, "#dcd5c3", tuck=True, under=True, seed=seed)
    j = saco(o, pick(seed, "#24222a", "#3a3632", "#4a4540"), open_=.15, lapel=6.5, seed=seed, **kw)
    kerchief(o, pick(seed, "black", "wine", "indigo"), r=.7, back=0, ends=(7, 6), seed=seed)
    o.belt("waist", 4.6, "leather #1f1712"), frame_buckle(o, 0, Z("waist"), 5.4, 5.0, "brass", plate=True)
    return dict(trousers=t, shirt=c, coat=j)


# ---------------------------------------------------------------- Brazil
@dress("gaucho lancer | gaucho", "brazilian", "average", "lancer", ("gaucho_hat", {}), ("riding boot", "#3a2417"), [("gaucho_lance", "R")], "felt hat over a head cloth (gaucho_scarf), boots of colt hide or riding boots with great spurs; gaucho_lance, bolas, facon at the back (part of the set); 1835-1870; a rider")
def s_gaucho(o, seed=0, over="pala", style=None, **kw):
    d = drawers(o, length=.90, lace=9, seed=seed)
    c = shirt(o, pick(seed, "white", "#852a22", "white"), tuck=True, open_=5, ease=.85, seed=seed)
    ch = chiripa(o, pick(seed, None, woven("stripes", spec="crimson 3 black 1.4 crimson 3 cream .8"), woven("pampa", ground="umber")), style or pick(seed, "legs", "skirt", "legs"), seed=seed)
    guaiaca(o, seed=seed), facon(o)
    kerchief(o, pick(seed, "crimson", "#ddd6c4", "indigo"), seed=seed)
    p = poncho(o, woven("manta", **pick(seed, dict(ground="indigo", accent="crimson"), dict(), dict(ground="umber", accent="ochre"))), hem="waist", arm=.44, fringe_=5, seed=seed, **kw) if over == "pala" else over_shoulder(o, woven("manta"), seed=seed) if over else None
    return dict(drawers=d, shirt=c, chiripa=ch, poncho=p)


@dress("gaucho in bombachas | farroupilha", "brazilian", "average", "rider", ("gaucho_hat", {}), ("riding boot", "#2e1d14"), [("spencer carbine", "R")], "bombachas tucked into boots, red kerchief; 1865 on")
def s_bombacha(o, seed=0, over=None, **kw):
    t = bombacha(o, pick(seed, "#8a7a5c", "#4a4a52", "#b9ad92"), tuck=.58, seed=seed)
    c = shirt(o, pick(seed, "#ddd6c4", woven("check"), "#8f2a22"), tuck=True, open_=3, seed=seed)
    guaiaca(o, seed=seed), facon(o)
    kerchief(o, pick(seed, "crimson", "crimson", "#ddd6c4"), seed=seed)
    p = poncho(o, over if isinstance(over, str) else woven("manta"), hem="seat", arm=.6, fringe_=5, seed=seed) if over else None
    return dict(trousers=t, shirt=c, poncho=p)


@dress("jagunco | canudos | cangaceiro", "sertanejo", "wiry", "rifle", ("jagunco", {}), "leather sandal", [("trabuco", "R")], "leather hat (jagunco or cangaceiro); trabuco, Comblain, long knife (facon), sandals; amulets; 1896-97")
def s_jagunco(o, seed=0, belts=1, plate_=True, **kw):
    m = pick(seed, HIDE, "leather #74482a rough=.78 wear=.6 dirt=.4", "leather #9a673c rough=.8 wear=.6 dirt=.35")
    c = shirt(o, pick(seed, "#b9ad92", "#8a94a0", "#cfc4a8"), tuck=True, under=True, seed=seed)
    t = perneiras(o, m, seed=seed)
    b = peitoral(o, m, seed=seed) if plate_ else None
    j = gibao(o, m, open_=.95 if plate_ else .35, seed=seed, **kw)
    bag(o, -85, 6.95, 22, 20, 5, "canvas #8d7d5a dirt=.5", "canvas #8d7d5a", side=1, cm=4, seed=seed)
    if belts:
        cartridge_belts(o, 0, seed=seed, gap=1.9)
    amulets(o, 2, seed=seed)
    return dict(shirt=c, leggings=t, plate=b, jacket=j)


@dress("henrique dias company | black soldier of pernambuco", "afro-brazilian", "strong", "musket", None, "bare", [("matchlock musket", "R")], "free Black soldiers of the Dutch war 1633-1654: bare feet, felt hat or bare head; matchlock, sword, spear; bandolier with powder flasks")
def s_dias(o, seed=0, armour=None, **kw):
    t = trousers(o, pick(seed, "#c8bda2", "#8a3a2a", "#6a5a42"), length=.56, wide=1.35, tie=pick(seed, "cream", None), rag=0 if seed % 2 == 0 else 4, seed=seed)
    c = shirt(o, pick(seed, *WHITES), open_=9, sleeve=pick(seed, "rolled", "long", "torn"), rag=3 if seed % 3 == 2 else 0, tuck=True, seed=seed)
    a = escaupil(o, "#c9b88e", "squares", "hip", None, "#6a4a2c", seed=seed) if (armour if armour is not None else seed % 2 == 0) else None
    sash(o, pick(seed, "crimson", "indigo", "ochre"), 8, seed=seed)
    return dict(breeches=t, shirt=c, armour=a)


@dress("jangadeiro | raft fisherman", "brazilian", "wiry", "staff", STRAW, "bare", [("staff", "R")], "sailors of the jangada: shirt and short trousers dyed brown with mangrove bark, straw hat")
def s_jangadeiro(o, seed=0, **kw):
    a = pick(seed, "#a5693f", "#8a5636", "#b98a5a")
    t = trousers(o, a, length=.60, wide=1.2, patches=1 + seed % 2, roll=3 * (seed % 2), seed=seed)
    c = shirt(o, tone("cotton " + a, 1.1, dirt=.5), open_=8, sleeve=pick(seed, "rolled", "long"), collar="none", seed=seed)
    return dict(trousers=t, shirt=c)


# ---------------------------------------------------------------- Mapuche
@dress("werken | mapuche messenger", "mapuche", "average", "staff", ("mapuche_band", {}), ("leather sandal", "#4a2f1c"), [("staff", "R")], "messenger with poncho and headband (mapuche_band); bare feet or colt-hide boots; staff, bolas")
def s_werken(o, seed=0, **kw):
    c = chiripa(o, pick(seed, "wool #1c1a1e", woven("manta")), "skirt", hem=2.4, seed=seed)
    woven_belt(o, woven("trariwe"), width=8, knot=60, seed=seed)
    p = poncho(o, woven("makun", **pick(seed, dict(), dict(ground="black", core="red"), dict(ground="wine", core="black", light="cream"))), hem="seat", arm=.52, fringe_=4, fringe_mats=["black"], seed=seed, **kw)
    return dict(chiripa=c, poncho=p)


@dress("lautaro's pikeman | mapuche pikeman", "mapuche", "strong", "pike", ("mapuche_helmet", {}), "bare", [("mapuche_lance", "R")], "helmet of hide, long cane pike (mapuche_lance or pike), clubs; barefoot; 1553")
def s_lautaro(o, seed=0, motif=None, cape_=False, **kw):
    k = chiripa(o, pick(seed, "wool #2a2422", "wool #4a3a2a"), "skirt", hem=4.3, seed=seed)
    c = coselete(o, pick(seed, "red", "#b0522a", "indigo"), motif or pick(seed, "star", "zigzag", "cross"), seed=seed, **kw)
    woven_belt(o, woven("trariwe"), width=7, knot=70, seed=seed)
    t = cloak(o, pick(seed, "wool #a8502a", "wool #3a2c24"), hem="knee", how="pin", at=-40, seed=seed) if cape_ else None
    for b in ("LLeg", "RLeg"):
        o.band(b, .58, 2.6, "leather #6a4526 wear=.6")
    return dict(kilt=k, armour=c, cloak=t)


@dress("boroano gunner", "mapuche", "average", "musket", ("mapuche_helmet", {}), "bare", [("arquebus", "R")], "taken arquebus or musket, powder horn; helmet of hide or mapuche_band")
def s_boroano(o, seed=0, **kw):
    k = chiripa(o, pick(seed, "wool #1c1a1e", "wool #5a2a22"), "skirt", hem=3.4, seed=seed)
    c = coselete(o, pick(seed, "indigo", "red"), pick(seed, "lines", "zigzag"), hem=5.9, seed=seed) if seed % 2 == 0 else poncho(o, woven("makun", plain=1), hem="hip", arm=.42, seed=seed)
    woven_belt(o, woven("trariwe"), width=7, knot=-70, seed=seed)
    bag(o, -84, 7.0, 15, 15, 4, "hide #8a6238", "leather #4a2f1c", seed=seed)
    return dict(kilt=k, armour=c)


@dress("lof levy | mapuche clubman", "mapuche", "average", "axe", ("mapuche_feathers", {}), "bare", [("ball_club", "R")], "family levy: bare chest, headband with feathers, clubs, stones, lances")
def s_lof(o, seed=0, **kw):
    k = chiripa(o, pick(seed, woven("pampa", ground="umber"), "wool #5a3a2a", woven("stripes", spec="walnut 4 black 1.6 cream .8")), "skirt", hem=pick(seed, 3.9, 4.4, 3.4), seed=seed)
    woven_belt(o, woven("trariwe"), width=8, knot=20, ends=(28, 22), seed=seed)
    c = cloak(o, pick(seed, "hide #7a5636", "wool #3a2c24"), hem="seat", how="pin", at=-35, seed=seed) if seed % 2 else None
    necklace(o, 12, .45, beads=["bone", "lacquer #7a1f1c", "bone"], gap=1.1)
    return dict(kilt=k, cloak=c)


@dress("ranquel | ranquel foot", "mapuche", "wiry", "spear", ("mapuche_band", {}), "colt boot", [("gaucho_lance", "R")], "Ranqueles of the pampa, 19th century: headband, poncho, long knife at the back, colt-hide boots; lance, bolas")
def s_ranquel(o, seed=0, **kw):
    d = drawers(o, length=.84, lace=0 if seed % 2 == 0 else 7, seed=seed)
    k = chiripa(o, pick(seed, None, woven("stripes", spec="indigo 4 ash 1 wine 2 ash 1")), pick(seed, "legs", "skirt"), seed=seed)
    guaiaca(o, coins=0 if seed % 2 == 0 else 8, rastra=False, seed=seed), facon(o)
    c = poncho(o, woven("pampa", ground=pick(seed, "wine", "ash", "umber"), h=150), hem="waist", arm=.50, fringe_=5, seed=seed, **kw)
    return dict(drawers=d, chiripa=k, poncho=c)


@dress("malon raider | cona | cona lancer", "mapuche", "strong", "lancer", ("mapuche_red", {}), "bare", [("mapuche_lance", "R")], "bare chest painted, long hair with a red headband, five-metre lance, silver spurs; a rider")
def s_cona(o, seed=0, **kw):
    k = chiripa(o, pick(seed, "wool #1f2b4a", woven("manta"), "wool #7a2320"), pick(seed, "legs", "skirt"), hem=3.4, length=.44, sag=12, seed=seed)
    woven_belt(o, woven("trariwe"), width=8, knot=150, ends=(30, 24), seed=seed)
    c = over_shoulder(o, woven("makun"), side=1, front=6.8, back=5.8, fringe_=4, seed=seed) if seed % 3 == 2 else None
    necklace(o, 13, .40, beads=["silver", "lacquer #7a1f1c"], gap=1.1)
    for b in ("LArm", "RArm"):
        o.band(b, .28, 1.6, "leather #3a2417")
    return dict(chiripa=k, cloth=c)


@dress("boleadora hunter", "mapuche", "wiry", "rider", ("mapuche_band", {}), "colt boot", [("bolas", "R")], "three-ball sling (bolas) from the saddle, more bolas round the waist; a rider")
def s_boleadora(o, seed=0, **kw):
    c = shirt(o, pick(seed, "#c8bda2", "#8a94a0"), open_=12, sleeve="rolled", tuck=True, seed=seed)
    k = chiripa(o, pick(seed, None, "wool #3a2c24"), "legs", length=.50, seed=seed)
    guaiaca(o, coins=6, rastra=False, seed=seed), facon(o)
    b = blanket_roll(o, woven("makun", plain=1), side=-1)
    return dict(shirt=c, chiripa=k, roll=b)


@dress("longko | rising of 1881", "mapuche", "average", "rifle", ("trarilonko", {}), ("riding boot", "#2e1d14"), [("winchester 1873", "R")], "chief with silver headband (trarilonko), boots with silver spurs; Winchester, Remington or lance")
def s_longko(o, seed=0, silver=True, **kw):
    t = trousers(o, "wool #1f1d22", length=.95, wide=.9, tuck=.58, seed=seed)
    c = shirt(o, "white", ease=.7, seed=seed, hem="hip")
    p = poncho(o, woven("makun", **pick(seed, dict(ground="black", core="red"), dict(ground="indigo"), dict(ground="wine", core="black"))), hem="seat", arm=.60, fringe_=5, fringe_mats=["black", "red"], seed=seed, **kw)
    if silver:
        trapelakucha(o, 10.0)
    return dict(trousers=t, shirt=c, poncho=p)


@dress("ranquil rebel | chilean farmer", "chilean", "average", "rifle", ("huaso_hat", {}), "ankle boot", [("winchester 1873", "R")], "farmers and gold washers of the 1934 rising: felt hat, manta, shotgun, old Winchester, axe")
def s_ranquil(o, seed=0, worn=None, **kw):
    t = trousers(o, pick(seed, "wool #4a4642", "#6a5f4a", "wool #3a3a40"), length=.96, wide=.95, fly=True, pockets=True, patches=2, seed=seed)
    c = shirt(o, pick(seed, woven("check", ground="ash", line="blue"), "#cfc4a8", "#8a7f6a"), open_=4, tuck=True, ease=.75, under=(worn or pick(seed, "manta", "saco")) == "saco", seed=seed)
    k = worn or pick(seed, "manta", "saco")
    p = poncho(o, woven("manta", ground="umber", accent="wine"), hem="hip", arm=.55, fringe_=3, seed=seed, **kw) if k == "manta" else saco(o, "#4a4540", open_=.9, patches=2, seed=seed)
    kerchief(o, pick(seed, "wine", None), seed=seed)
    return dict(trousers=t, shirt=c, over=p)


@dress("mapuche woman | machi", "mapuche", "woman", "staff", ("trarilonko", {}), "bare", [], "women of the Mapuche: chamal, shawl, great silver ornaments, plaits; female=True")
def s_chamal(o, seed=0, shawl=True, **kw):
    c = chamal(o, seed=seed)
    k = cloak(o, "wool #1f2b4a", hem="thigh", how="pin", at=0, border="red", seed=seed) if shawl else None
    trapelakucha(o, 9.7), sukill(o, 9.7, -8.5)
    return dict(dress=c, shawl=k)


def stitches_strap(o, P, N, off, mt="#8c2b22", gap=1.0, r=.10):
    """a row of stitches along a strap (P, N from o.sling or o.belt), off cm from its middle"""
    q, n, t, a = along(P, N, gap)
    W = o.weights(Part(q, lv=[], fs=[0]), smooth=0).w
    o.layer(many(thread(gap * .62, r, stuff(mt)), q + a * off * CM, t, a, n, W), "bandolier", None, False, grow=False)


def names(all_=False):
    """names of the sets (all_: also the second names)"""
    return [n for n, s in SETS.items() if all_ or not s["alias"]]


def find(name):
    if name in SETS:
        return name
    m = [n for n in SETS if name.lower() in n]
    if not m:
        raise KeyError("no set '%s'; known: %s" % (name, ", ".join(names())))
    return m[0]


def wear(o, name, **kw):
    """dresses an Outfit or Soldier as "zapatista", "gaucho lancer" ... (names()); seed=0.. gives other colours and pieces; further options: see GUIDE_latin.md. Returns {name: Cloth}"""
    return {k: c for k, c in SETS[find(name)]["fn"](o, **kw).items() if c is not None}


def soldier(name, title=None, fights=None, seed=0, hat=True, shoes=True, weapon=True, opts=None, **person):
    """a finished Soldier (kit/soldier.py) with clothes, hat, shoes and weapon of the set; add what you like, then return s.done("dry").
    hat, shoes, weapon: True = as in the set, None = none (then call s.hat ... yourself); opts: options of the set; person: who, variant, age, build, hair, beard ... as in Soldier"""
    from .soldier import Soldier
    d = SETS[find(name)]
    s = Soldier(title or name.title(), fights or d["fights"], person.pop("who", d["who"]), person.pop("build", d["body"]), seed=seed, **{**(dict(female=True) if d["body"] == "woman" else {}), **dict(variant=seed), **person})
    s.cloths = wear(s, name, seed=seed, **(opts or {}))
    if shoes and d["shoes"]:
        s.shoes(*(d["shoes"] if isinstance(d["shoes"], tuple) else (d["shoes"],)))
    if hat and d["hat"]:
        s.hat(d["hat"][0], **d["hat"][1])
    if weapon:
        for w, h in d["weapon"]:
            s.weapon(w, hand=h)
    return s


def _opened(fn):
    """a Soldier may stand where an Outfit is asked for"""
    @functools.wraps(fn)
    def g(o, *a, **k):
        return fn(o if isinstance(o, Outfit) else o.o, *a, **k)
    return g


for _n, _f in list(globals().items()):
    if inspect.isfunction(_f) and _f.__module__ == __name__ and next(iter(inspect.signature(_f).parameters), "") == "o" and not _n.startswith("_"):
        globals()[_n] = _opened(_f)
