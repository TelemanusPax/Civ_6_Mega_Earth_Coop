"""Clothes of Vietnam, Java and Aotearoa, 1500-1960. See GUIDE_sea.md.
o = Outfit(Body("lean")); trousers(o); c = ngu_than(o, "silk #17181f"); front_sash(o); o.dress(f)      or, a whole man:   wear(o, "linh tap")
Every garment is one call with an Outfit o and returns its Cloth (or Part). Lengths, widths in cm; heights = names or units; angles in degrees (0 front, 90 left), as in garment.py.
Patterned cloth is a material text too: "parang #2b1d18 #dfcda2 #8a5a30 size=.6", "lurik rows=patangpuluh", "taniko", "ran", "jarai" ... (see PAT); S(text) makes it known to mat.py."""
import functools, zlib
import numpy as np
import bpy
from . import mat
from .core import *
from .core import CM
from .skin import neighbours, spread, step
from .drape import FABRIC, Shape
from .garment import Z, lin, thicken
from .mat import rgb, shade, toward
RNG = np.random.default_rng
INDIGO, NAU, BLACK, RED, WHITE, CREAM = "#252c48", "#5b3626", "#1a1a1e", "#9c1f1c", "#e6e1d4", "#d9cfb4"
KHAKI, FLAX, BLUE = "#a8976a", "#c4ab74", "#2f4a7a"


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def wob(x, seed=0, n=5, lo=.4, hi=2.6):
    """soft random waves of x, about -1..1"""
    r = RNG(seed)
    k, p, a = r.uniform(lo, hi, n), r.uniform(0, 6.28, n), r.uniform(.5, 1, n)
    return sum(a[i] * np.sin(k[i] * np.asarray(x, float) + p[i]) for i in range(n)) / a.sum() * 1.4


# ================================================================ drawn patterns: tiles in cm that repeat without seams
def scr(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


class Tile:
    def __init__(self, w, h, bg="#ffffff", px=24):
        nx, ny = max(8, int(round(w * px))), max(8, int(round(h * px)))
        self.w, self.h, self.e = w, h, .6 * w / nx
        self.X, self.Y = np.meshgrid((np.arange(nx) + .5) * w / nx, (np.arange(ny) + .5) * h / ny)
        self.c, self.z = np.ones((ny, nx, 3)) * scr(bg), None

    def rel(self, x, y):
        return (self.X - x + self.w / 2) % self.w - self.w / 2, (self.Y - y + self.h / 2) % self.h - self.h / 2

    def put(self, d, c, a=1.0):
        """colour where the distance d (cm) is below 0"""
        self.c += (scr(c) - self.c) * (np.clip(.5 - d / (2 * self.e), 0, 1) * a)[..., None]
        return self

    def ell(self, x, y, a, b, c, turn=0.0):
        u, v = self.rel(x, y)
        k, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        return self.put((np.hypot((u * k + v * s) / a, (v * k - u * s) / b) - 1) * min(a, b), c)

    def line(self, P, t, c):
        P = np.asarray(P, float)
        T = np.broadcast_to(np.asarray(t, float), (len(P),)) / 2
        best = np.full(self.X.shape, 1e3)
        for a, b, r0, r1 in zip(P[:-1], P[1:], T[:-1], T[1:]):
            d = b - a
            u, v = self.rel(*(a + b) / 2)
            k = np.clip(((u + d[0] / 2) * d[0] + (v + d[1] / 2) * d[1]) / max(d @ d, 1e-9), 0, 1)
            best = np.minimum(best, np.hypot(u + d[0] / 2 - k * d[0], v + d[1] / 2 - k * d[1]) - r0 - (r1 - r0) * k)
        return self.put(best, c)

    def cells(self, n, m):
        """whole numbers of n x m square stitches, for woven and twined patterns"""
        return np.floor(self.X / self.w * n), np.floor(self.Y / self.h * m)

    def index(self, I, cols):
        self.c = np.stack([scr(c) for c in cols])[np.asarray(I, int) % len(cols)]
        return self


def rows_of(text):
    """'#aabbcc:1.5,#223344:.2' -> [(colour, cm), ...]"""
    return [(q.split(":")[0], float(q.split(":")[1]) if ":" in q else 1.0) for q in text.split(",")]


def stripes(rows, along=2.0, px=24):
    """threads running along y, colours side by side in x"""
    w = sum(r[1] for r in rows)
    t = Tile(w, along, rows[0][0], max(px, 160 / w))
    x = 0
    for c, d in rows:
        t.put(np.abs(t.rel(x + d / 2, 0)[0]) - d / 2, c)
        x += d
    return t


PAT = {}


def pat(*names):
    def put(fn):
        for n in names:
            PAT[n] = fn
        return fn
    return put


@pat("parang")
def _parang(g="#2b1d18", l="#dfcda2", b="#8a5a30", **k):        # Java: diagonal bands of S-shaped blades
    L = 14.0
    t = Tile(L, L, g, 26)
    P = L / 2 ** .5
    a, q = (t.X + t.Y) / 2 ** .5 / P * 8, ((t.X - t.Y) / 2 ** .5 / P * 2)
    v = q % 1
    c = (a - .9 * v - .17 * np.sin(2 * np.pi * v) + .5) % 1 - .5
    w = .37 * np.sin(np.pi * np.clip((v - .1) / .8, 0, 1)) ** .7
    t.put((np.abs(c) - w) * P / 8 * .8, l)
    t.put((np.abs(c + .10 * np.cos(np.pi * v)) - w * .26) * P / 8 + (np.abs(v - .5) > .30) * 9, b)
    e = np.minimum(v, 1 - v) * P / 2
    t.put(np.abs(e - .40) - .055, l)
    return t.put((np.abs((a * 1.0 + .5) % 1 - .5) * P / 8 * .55 + e) - .24, l)


@pat("kawung")
def _kawung(g="#241a18", l="#e0cfa6", b="#7a4a26", **k):        # Java: four oval palm fruits
    t = Tile(4, 4, g, 40)
    for i in range(2):
        for j in range(2):
            for q in (45, 135, 225, 315):
                u, v = 1 + 2 * i + .69 * np.cos(np.radians(q)), 1 + 2 * j + .69 * np.sin(np.radians(q))
                t.ell(u, v, .66, .38, l, q).ell(u, v, .46, .07, b, q)
            t.ell(2 + 2 * i, 2 + 2 * j, .16, .16, l, 45)
            t.ell(1 + 2 * i, 1 + 2 * j, .08, .08, l)
    return t


@pat("truntum")
def _truntum(g="#231b20", l="#dcc89c", b="#8a5a30", **k):       # Java: small star flowers
    t = Tile(5, 5, g, 30)
    for i in range(2):
        for j in range(2):
            for o in (0, 1.25):
                x, y = 2.5 * i + o + .6, 2.5 * j + o + .6
                for q in range(0, 360, 45):
                    t.ell(x + .36 * np.cos(np.radians(q)), y + .36 * np.sin(np.radians(q)), .25, .075, l if q % 90 else b, q)
                t.ell(x, y, .11, .11, l)
            t.ell(2.5 * i + 1.85, 2.5 * j + .6, .07, .07, l).ell(2.5 * i + .6, 2.5 * j + 1.85, .07, .07, l)
    return t


@pat("semen")
def _semen(g="#ded0ac", l="#3a241a", b="#8f5f34", **k):         # Java: tendrils, wings and leaves on a light or dark ground
    r = RNG(int(k.get("seed", 4)))
    t = Tile(16, 16, g, 24)
    for i in range(4):
        for j in range(4):
            x, y, q = 4 * i + 2 + r.uniform(-.4, .4) + 2 * (j % 2), 4 * j + 2 + r.uniform(-.3, .3), r.uniform(0, 360)
            if (i + j) % 2:                                     # a pair of wings
                for s in (1, -1):
                    for f in range(5):
                        a = np.radians(90 - s * (18 + 21 * f))
                        t.ell(x + s * .3 + .95 * np.cos(a), y - .5 + .95 * np.sin(a), .95 - .08 * f, .19, b if f % 2 else l, np.degrees(a))
                t.ell(x, y - .7, .32, .55, l)
            else:                                               # a scroll with leaves
                h, s = np.linspace(0, 1, 26), 1 if i % 2 else -1
                a = np.radians(q) + s * h * 7.5
                t.line(np.stack([x + 1.5 * (1 - .85 * h) * np.cos(a), y + 1.5 * (1 - .85 * h) * np.sin(a)], 1), .28 - .16 * h, l)
                for m in range(6):
                    a = np.radians(q + m * 60)
                    t.ell(x + 1.65 * np.cos(a), y + 1.65 * np.sin(a), .55, .2, b if m % 2 else l, np.degrees(a) + 40 * s)
    for _ in range(260):
        t.ell(r.uniform(0, 16), r.uniform(0, 16), .055, .055, l)
    return t


@pat("ceplok")
def _ceplok(g="#2c1f1a", l="#dcc99c", b="#96612f", **k):        # Java: rosettes in squares
    t = Tile(5, 5, g, 34)
    e = np.minimum(np.minimum(t.X, 5 - t.X), np.minimum(t.Y, 5 - t.Y))
    t.put(e - .06, l).put(np.abs(e - .3) - .05, b)
    for q in range(0, 360, 45):
        c, s = np.cos(np.radians(q)), np.sin(np.radians(q))
        t.ell(2.5 + 1.1 * c, 2.5 + 1.1 * s, .62, .26, l if q % 90 else b, q).ell(2.5 + 1.1 * c, 2.5 + 1.1 * s, .36, .06, g, q)
    t.ell(2.5, 2.5, .34, .34, l).ell(2.5, 2.5, .17, .17, b)
    for x, y in ((.85, .85), (4.15, .85), (.85, 4.15), (4.15, 4.15)):
        t.ell(x, y, .3, .3, b).ell(x, y, .13, .13, l)
    return t


LURIK = dict(patangpuluh="#1d2130:.9,#d8d2c2:.16,#1d2130:.34,#d8d2c2:.16,#1d2130:.9,#8a2a24:.2", jagakarya="#20242e:.5,#c9c4b4:.24,#20242e:.5,#5a6a86:.3", mantrijeron="#e2dccb:.7,#22283a:.42,#e2dccb:.2,#22283a:.42",
             ketanggung="#17181c:.6,#e4dfd0:.45,#17181c:.18,#e4dfd0:.18", surjan="#6a4a2c:.8,#2a2320:.25,#b59a68:.18,#2a2320:.25,#6a4a2c:.4,#3a4a3c:.2", brown="#4a3222:.9,#c4a878:.14,#20180f:.3,#c4a878:.14", blue="#27324a:1.0,#aab0b8:.12,#27324a:.3,#aab0b8:.12",
             tumenggungan="#2a2420:.35,#8c6a42:.35,#2a2420:.35,#3c4a64:.35", green="#33432f:.8,#c8b878:.14,#1d241a:.3,#c8b878:.14")


@pat("lurik", "stripes")
def _lurik(*c, rows="surjan", **k):                             # woven stripes along the threads: a name from LURIK or "#colour:cm,#colour:cm"
    return stripes(rows_of(LURIK.get(rows, rows)))


@pat("ran", "check")
def _ran(a="#e8e3d6", b="#1b1b20", **k):                        # khan ran, gingham: woven squares
    t = Tile(4, 4, a, 40)
    f = ((t.X % 1 < .5) * 1.0 + (t.Y % 1 < .5)) / 2
    f = f + .12 * np.where((np.floor(t.X * 20) + np.floor(t.Y * 20)) % 2 > 0, 1, -1) * (np.abs(f - .5) < .1)
    t.c = scr(a) + (scr(b) - scr(a)) * f[..., None]
    return t


@pat("plaid")
def _plaid(a="#5a2a24", b="#23262e", c="#c8b27a", d="#33483a", **k):       # shawls and blankets
    t = Tile(16, 16, a, 16)
    for q in (t.X, t.Y):
        for m, w, h, f in ((4, 5.0, b, .5), (4, .5, c, .55), (12, 3.2, d, .5), (10.2, .35, c, .5), (13.8, .35, c, .5), (8, .4, b, .5)):
            t.put(np.abs((q - m + 8) % 16 - 8) - w / 2, h, f)
    return t


def chart(rows, cols, cell, n=None):
    """a pattern written as rows of digits (colour numbers), one digit = one stitch of `cell` cm"""
    A = np.array([[int(x) for x in r] for r in rows])[::-1]
    t = Tile(A.shape[1] * cell, A.shape[0] * cell, px=max(16, 6 / cell))
    I, J = t.cells(A.shape[1], A.shape[0])
    t.index(A[J.astype(int), I.astype(int)], cols)
    a = .5 + .5 * np.cos(2 * np.pi * t.X / cell) * np.cos(2 * np.pi * t.Y / cell)
    t.c = t.c * (.86 + .14 * a)[..., None]
    t.z = .04 * a
    return t


@pat("taniko", "waharua")
def _taniko(a="#17130f", b="#e2d8bd", c="#8c2f1c", d="#c08a3a", **k):      # Maori borders: nested diamonds between rows of teeth
    n, m = 32, 26
    t = Tile(n * .28, m * .28, px=24)
    I, J = t.cells(n, m)
    r = np.abs(I + .5 - n / 2) + np.abs(J + .5 - m / 2) * 1.6
    k_ = np.floor(r / 3.1)
    c_ = np.where(k_ < 5, [0, 1, 2, 1, 0][0] * 0 + np.array([2, 1, 0, 3, 0, 1])[np.minimum(k_, 5).astype(int)], 0)
    c_ = np.where(k_ >= 5, np.where(((I + J) % 8 < 4), 2, 0), c_)
    e = np.minimum(J, m - 1 - J)
    tooth = np.abs((I % 8) - 3.5)
    c_ = np.where(e < 4, np.where(tooth < e + .6, 1, 0), c_)
    c_ = np.where(e == 4, 0, c_)
    t.index(c_, (a, b, c, d))
    q = .5 + .5 * np.cos(2 * np.pi * t.X / .28) * np.cos(np.pi * 2 * t.Y / .28)
    t.c, t.z = t.c * (.84 + .16 * q)[..., None], .05 * q
    return t


@pat("niho", "aronui")
def _niho(a="#17130f", b="#e2d8bd", c="#8c2f1c", d="#c08a3a", **k):        # Maori: rows of triangles (teeth of the taniwha)
    n, m = 24, 24
    t = Tile(n * .28, m * .28, px=24)
    I, J = t.cells(n, m)
    row = np.floor(J / 8)
    x = (I + 6 * (row % 2)) % 12
    up = np.abs(x - 5.5) < (J % 8) * .75 + .3
    ins = np.abs(x - 5.5) < (J % 8) * .75 - 2.4
    c_ = np.where(up, np.where(ins, np.where(row % 3 == 1, 3, 2), 1), 0)
    t.index(np.where(J % 8 == 0, 0, c_), (a, b, c, d))
    q = .5 + .5 * np.cos(2 * np.pi * t.X / .28) * np.cos(np.pi * 2 * t.Y / .28)
    t.c, t.z = t.c * (.84 + .16 * q)[..., None], .05 * q
    return t


@pat("jarai", "bana", "montagnard")
def _jarai(g="#17161c", r="#a3241c", w="#e4dcc8", y="#c8952e", **k):       # highland loincloths: black cloth, red and white bands with lozenges along the edges (bands run along y)
    n = 34
    half = "0000000010121013" + "3" + "0"
    cell = .3
    H = 16
    A = np.zeros((H, n), int)
    for j in range(H):
        z = abs((j % 8) - 3.5)
        A[j, 9], A[j, 10], A[j, 24], A[j, 23] = 1, 2, 1, 2
        for x in range(11, 23):
            q = abs(x - 16.5) + z * 1.2
            A[j, x] = 2 if 4.0 < q < 5.2 else 3 if q < 1.6 else 1 if q < 4.0 else 0
        for x in (3, 30):
            A[j, x] = 1
        for x in (5, 28):
            A[j, x] = 2 if j % 4 < 2 else 1
    return chart(["".join(map(str, r_)) for r_ in A], (g, r, w, y), cell)


@pat("ede")
def _ede(g="#17161c", r="#a3241c", w="#d9b04a", y="#e4dcc8", **k):         # Ede and M'nong hems: narrow bands across the cloth (bands run along x)
    A = np.zeros((30, 8), int)
    for j, c in ((2, 1), (3, 1), (4, 3), (6, 1), (7, 1), (8, 1), (13, 1), (14, 1), (15, 1), (17, 3), (18, 1), (19, 1)):
        A[j] = c
    for i in range(8):
        A[10 + (i % 4 if i % 4 < 3 else 1), i] = 2
        A[22 + (i % 2), i] = 1
    return chart(["".join(map(str, r_)) for r_ in A], (g, r, w, y), .3)


@pat("cindhe")
def _cindhe(g="#8a1f1c", l="#d8b25a", b="#2c4a34", **k):        # patola silk of the Javanese courts: eight-petalled stars in a lattice
    t = Tile(6, 6, g, 26)
    for o in (0, 3):
        t.line([(o - 3, -3), (o + 3, 3)], .16, l).line([(o - 3, 3), (o + 3, -3)], .16, l)
    for x, y in ((3, 0), (0, 3)):
        for q in range(0, 360, 45):
            t.ell(x + .55 * np.cos(np.radians(q)), y + .55 * np.sin(np.radians(q)), .42, .15, l if q % 90 else b, q)
        t.ell(x, y, .16, .16, "#e8dcc0")
    for x, y in ((0, 0), (3, 3)):
        t.ell(x, y, .3, .3, b).ell(x, y, .13, .13, l)
    return t


@pat("songket", "embroidery")
def _songket(g="#1d1a22", l="#d2a548", b="#d2a548", **k):       # gold thread: vines and flowers; gold=1 makes it shine
    t = Tile(8, 8, g, 26)
    for i in range(2):
        for j in range(2):
            x, y = 4 * i + 2, 4 * j + 2
            for q in range(0, 360, 60):
                t.ell(x + .55 * np.cos(np.radians(q)), y + .55 * np.sin(np.radians(q)), .36, .2, l, q)
            t.ell(x, y, .16, .16, l)
            for s in (1, -1):
                h = np.linspace(0, 1, 18)
                a = s * (h * 5.6 + .4)
                t.line(np.stack([x + s * 1.9 + 1.0 * (1 - .75 * h) * np.cos(a), y + 1.6 + 1.0 * (1 - .75 * h) * np.sin(a)], 1), .17 - .09 * h, b)
    return t


@pat("mat")
def _mat(a="#c4ab74", b="#a88c56", **k):                        # plaited flax or pandanus: strips over and under
    t = Tile(4, 4, a, 34)
    I, J = np.floor(t.X), np.floor(t.Y)
    x, y = t.X % 1 - .5, t.Y % 1 - .5
    on = (I + J) % 2 > 0
    z = np.where(on, np.cos(np.pi * y) * .8 + .2 * np.cos(np.pi * 2 * x), np.cos(np.pi * x) * .8 + .2 * np.cos(np.pi * 2 * y))
    f = np.sin((np.where(on, x, y) + I * .37 + J * .71) * 40) * .06
    t.c = (scr(a) + (scr(b) - scr(a)) * (.5 + .5 * np.sin(I * 2.1 + J * 1.3))[..., None]) * (.62 + .38 * np.clip(z, 0, 1) + f)[..., None]
    t.z = .12 * z
    return t


@pat("whatu")
def _whatu(a="#cdb98a", b="#8f7748", **k):                      # twined flax of the cloaks: fine warps, a double weft every 1.1 cm
    t = Tile(3.3, 3.3, a, 40)
    w = .5 + .5 * np.cos(2 * np.pi * t.X / .22)
    v = np.exp(-(((t.Y % 1.1) - .55) / .11) ** 2) * (.6 + .4 * np.cos(2 * np.pi * (t.X / .44 + t.Y)))
    t.c = scr(a) * (.72 + .28 * w)[..., None] * (1 - .35 * v)[..., None]
    t.z = .05 * w + .09 * v
    return t


@functools.lru_cache(64)
def tile(name, cols, kw):
    return PAT[name](*cols, **dict(kw))


def image(name, a, raw=False):
    old = bpy.data.images.get(name)
    if old:
        return old
    a = np.asarray(a, np.float32)
    a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
    q = np.ones(a.shape[:2] + (4,), np.float32)
    q[..., :3] = a
    im = bpy.data.images.new(name, a.shape[1], a.shape[0])
    if raw:
        im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.clip(q, 0, 1).ravel())
    im.pack()
    return im


def m_woven(name, pat_, cols, size=1.0, kind="cotton", turn=0.0, wear=.25, dirt=.2, fade=.12, gold=0, seed=0, x=0.0, y=0.0, rough=None, **kw):
    """cloth with a drawn pattern on the uv (real lengths). size: scale of the pattern; turn: degrees; x, y: cm it is moved; gold: number of the colour that is metal thread"""
    n = mat.Net(name)
    r, sheen, wb = dict(cotton=(.86, .15, .5), wool=(.95, .5, .6), silk=(.46, .3, .1), velvet=(.8, .9, .1), flax=(.72, .1, .3), linen=(.86, .1, .6)).get(kind, (.86, .15, .5))
    t = tile(pat_, tuple(cols), tuple(sorted((k, v) for k, v in kw.items())))
    key = "sea_%s_%08x" % (pat_, zlib.crc32(repr((pat_, cols, sorted(kw.items()))).encode()))
    v = n.put("ShaderNodeMapping", Vector=n.put("ShaderNodeUVMap", {"uv_map": "UVMap"}), Rotation=(0, 0, np.radians(turn)), Location=(x * CM, y * CM, 0))
    v = n.put("ShaderNodeMapping", Vector=v, Scale=(1 / (t.w * size * CM), 1 / (t.h * size * CM), 1))

    def tex(im):
        q = n.t.nodes.new("ShaderNodeTexImage")
        q.image = im
        n.t.links.new(v, q.inputs[0])
        return q.outputs[0]
    mul = lambda c, f, k: n.mix(f, c, tuple(k) if np.ndim(k) else (k,) * 3, "MULTIPLY")
    co = tex(image(key, t.c))
    co = n.mix(fade, co, (.36, .32, .26))
    co = mul(co, n.ramp(n.noise(.6, 4, .6, seed=seed), .3, .7), .80)
    co = mul(co, n.math("MULTIPLY", n.ramp(n.noise(10, 4, .7, seed=seed + 1), .4, .75), .3), .7)
    if wear:
        co = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear * .6), co, (.55, .5, .42), "SCREEN")
    co = mul(co, n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .55), .65), .45)
    co = mat.grime(n, co, dirt, seed)
    nm = None
    if t.z is not None:
        nm = n.bump(tex(image(key + "z", (t.z - t.z.min()) / max(np.ptp(t.z), 1e-6), True)), .8, np.ptp(t.z) * CM * size * 1.4)
    nm = n.bump(n.noise(80, 3, .7, seed=seed), .25 * wb, .012, nm)
    nm = n.bump(n.noise(2.4, 5, .55, dist=.6, seed=seed + 5), .22 if kind != "silk" else .12, .09, nm)
    ro, me = r if rough is None else rough, 0.0
    if gold:
        me = tex(image(key + "m%d" % gold, np.abs(t.c - scr(cols[int(gold)] if len(cols) > gold else "#d2a548")).sum(-1) < .3, True))
        ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", me, ro - .35))
    return n.finish(co, ro, me, nm, Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Sheen_Tint=(.8, .78, .75, 1), Specular_IOR_Level=.25 if kind != "silk" else .5)


HAN = {"勇": ["22,93 74,93 48,78", "25,76 25,38", "25,76 75,76 75,38", "25,63 73,63", "25,51 73,51", "50,76 50,40", "12,30 86,30 82,8 70,3", "48,40 44,22 30,9 14,2"], "兵": ["72,93 50,88 32,85", "34,86 32,42", "34,66 80,66", "64,66 64,42", "8,40 92,40", "38,30 28,16 12,4", "62,30 74,16 88,5"],
       "南": ["14,84 86,84", "50,97 50,68", "18,66 18,4", "18,66 82,66 82,8 72,4", "36,58 42,48", "64,58 58,48", "32,44 68,44", "28,28 72,28", "50,44 50,6"], "奮": ["12,90 88,90", "50,98 40,76 12,62", "52,88 66,72 90,62", "36,72 30,52", "34,64 74,64", "36,54 72,54", "36,44 72,44", "54,72 54,44", "22,34 78,34 78,4 22,4 22,34", "22,19 78,19", "50,34 50,4"]}


def m_badge(name, text="勇", ground=WHITE, ring=RED, ink="#1a1614", **kw):
    """round soldier's badge with a character; uv 0..1"""
    n = 256
    X, Y = np.meshgrid((np.arange(n) + .5) / n * 100, (np.arange(n) + .5) / n * 100)
    r = np.hypot(X - 50, Y - 50)
    k = lambda d: np.clip(.5 - d / .8, 0, 1)[..., None]
    c = np.ones((n, n, 3)) * scr(ground)
    c = c + (scr(ring) - c) * np.maximum(k(38 - r), 0)
    c = c + (scr(ink) - c) * np.maximum(k(np.abs(r - 38) - .9), k(np.abs(r - 47) - .8))
    g = list(text)
    s = .56 if len(g) == 1 else .40
    for i, ch in enumerate(g):
        oy = 50 if len(g) == 1 else 50 + (.5 - i) * 34
        d = np.full(X.shape, 99.0)
        for st in HAN.get(ch, HAN["勇"]):
            P = (np.array([[float(v) for v in q.split(",")] for q in st.split()]) - 50) * s + (50, oy)
            for a, b in zip(P[:-1], P[1:]):
                e = b - a
                q = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / (e @ e), 0, 1)
                d = np.minimum(d, np.hypot(X - a[0] - q * e[0], Y - a[1] - q * e[1]) - (3.4 - 1.3 * q) * s * 1.5)
        c = c + (scr(ink) - c) * k(d)
    m = mat.Net(name)
    q = m.t.nodes.new("ShaderNodeTexImage")
    q.image, q.extension = image("sea_badge_%08x" % zlib.crc32(name.encode()), c), "EXTEND"
    m.t.links.new(m.uv(1.0), q.inputs[0])
    co = mat.grime(m, m.mix(m.math("MULTIPLY", m.ramp(m.noise(3, 5, .6), .35, .7), .3), q.outputs[0], (.25, .2, .14)), .25)
    return m.finish(co, .88, 0, m.bump(m.noise(40, 3, .7), .2, .012))


OWN = dict(badge=m_badge)
USED = dict(wear=.4, dirt=.38)                                   # default of S() for plain cloth
FAB = dict(plaid="wool", mat="canvas", whatu="wool", taniko="wool", niho="wool", cindhe="silk", songket="silk")


def S(text, base="cotton"):
    """makes a material text of this module (or of headgear.py, textile.py) known to mat.py; a bare colour gets the kind in base. Returns the text"""
    if text is None or text in mat.DEFINED:
        return text
    if text[0] == "#":
        text = base + " " + text
    w = text.split()
    if w[0] in mat.KINDS:                                       # clothes in use are a little faded and dusty
        return text + "".join(" %s=%s" % q for q in USED.items() if q[0] + "=" not in text) if w[0] in ("cotton", "linen", "wool", "broadcloth", "canvas") else text
    cols, kw = [q for q in w[1:] if q[0] == "#"], {}
    for q in w[1:]:
        if "=" in q:
            k, v = q.split("=", 1)
            try:
                v = float(v)
            except ValueError:
                pass
            kw[k] = v
    if w[0] in PAT:
        return register(text, lambda nm: m_woven(nm, w[0], cols, **{**dict(kind=FAB.get(w[0], "cotton")), **kw}))
    if w[0] in OWN:
        return register(text, lambda nm: OWN[w[0]](nm, **kw))
    for m in ("textile", "headgear"):
        try:
            q = __import__("kit." + m, fromlist=["x"])
            for fn in ("know", "stuff", "S"):
                if hasattr(q, fn):
                    getattr(q, fn)(text)
                    if text in mat.DEFINED:
                        return text
        except Exception:
            pass
    raise ValueError("unknown material '%s'; patterns of wear_sea: %s" % (text, " ".join(PAT)))


BAND = dict(taniko=7.28, waharua=7.28, niho=6.72, aronui=6.72, ede=9.0)


def along(text, width):
    """material text for a belt, a trim or a border: the pattern runs along it and fits its width (cm)"""
    w = text.split()
    return S(text + ("" if "turn=" in text else " turn=90") + ("" if "size=" in text else " size=%.3g" % (width / BAND[w[0]]))) if w[0] in BAND else S(text)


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


def F(text, other="cotton"):
    """the cloth of the simulation for a material text"""
    w = text.split()
    k = dict(q.split("=", 1) for q in w if "=" in q).get("kind")
    return w[0] if w[0] in FABRIC else FAB.get(w[0]) or (k if k in FABRIC else other)


# ================================================================ helpers
def ready(o):
    """the body mesh ends in a sliver of the chin that catches collars and capes: the clothes ignore it"""
    if not getattr(o, "_sea", False):
        p = o.env.layers[0]
        c = p.centers()
        o.env = Shape([p.keep(~((c[:, 2] > 11.12) & (c[:, 0] > .62)))] + list(o.env.layers[1:]))
        o._core, o._sea = None, True
    return o


def neck_cut(r=7.2, v=0.0):
    """a clean round neck hole, lower in front than behind: the edge "neck" is one unbroken line, so collars and trims fit. r, v: radius and depth of the V in cm"""
    r, v = r * CM, v * CM

    def f(P):
        x, y = P[:, 0] - .12, P[:, 1]
        h = P[:, 2] - 11.15 + .36 * np.clip((x + .05) / .68, 0, 1.6) ** 1.3        # height above the seam of the collar
        g = r + np.where(h > 0, 1.0, .35) * h - np.hypot(x, y)
        if v:
            zb = 10.75 - v
            w = np.clip((P[:, 2] - zb) / max(v, .1), 0, 1.4) * r * .92
            g = np.maximum(g, np.where(P[:, 0] > .15, np.minimum(w - np.abs(y), P[:, 2] - zb), -1))
        return g
    return f


def top(o, label, m, cuts=None, h=.13, neck=(7.2, 0), **kw):
    """o.top with a clean neck hole; the shell ignores the head (its chin is no shoulder)"""
    ready(o)
    b, old = o.b, o.b.field
    b.field = lambda P: b.sculpt(P) + .45 * step(P[:, 2], 11.05, 11.4)
    try:
        c = o.top(label, m, cuts={**dict(neck=neck_cut(*neck)), **(cuts or {})}, h=h, neck=neck, **kw)
    finally:
        b.field = old
    return c


class Rim:
    """the round part of the neck edge of a garment as a smooth, symmetrical ring: what o.collar works on"""

    def __init__(self, c, gap=0.0):
        self.part, self.thick, self.label = c.part, c.thick, c.label
        P = np.concatenate([p for p, _, _ in c.edges("neck")])
        P = P[P[:, 2] > 10.66]
        a = np.arctan2(P[:, 1], P[:, 0] - .12)
        k = np.round(a / np.radians(6)).astype(int)             # every direction counts the same
        w = 1 / np.sqrt(np.bincount(k - k.min())[k - k.min()])
        B = lambda a: np.stack([np.cos(i * a) for i in range(5)], 1)
        fit = lambda q: np.linalg.lstsq(B(a) * w[:, None], q * w, rcond=None)[0]
        r, z, g = fit(np.hypot(P[:, 0] - .12, P[:, 1])), fit(P[:, 2]), max(np.abs(a).min(), .02) + gap * CM / .65
        t = np.linspace(g, 2 * np.pi - g, 90)
        R, e = B(t) @ r + .01, np.stack([np.cos(t), np.sin(t), 0 * t], 1)
        self.P, self.N = e * R[:, None] + np.stack([0 * t + .12, 0 * t, B(t) @ z - .02], 1), e

    def edge(self, name="neck", side=None, n=None, inset=0.0):
        if not n:
            return self.P, self.N, False
        i, k = np.linspace(0, 89, n), np.arange(90)
        return tuple(np.stack([np.interp(i, k, q[:, j]) for j in range(3)], 1) for q in (self.P, self.N)) + (False,)


def stand(o, c, height=3.2, fall=0.0, gap=0.0, **kw):
    """collar of a garment made with top(): standing, or turned down (fall cm); gap: cm more room in front. Other options as o.collar"""
    return o.collar(Rim(c, gap), height, fall, **{**dict(reach=0), **kw})


def shut(last, hem, gap=1.0):
    """front=... of a garment closed down to the height `last` and open below: no slit, so nothing gapes; draw the edge with front_edge()"""
    return [("neck", -1), (last + .03, -1), (last, .05), (Z(hem), gap)]


def front_edge(o, c, mat, hem, z=10.62, width=2.4, y=1.0, thick=.18):
    """the overlapping front of a closed garment: a raised strip with a clear edge"""
    h = np.linspace(z, Z(hem) + .06, 40)
    o.lace(c, o.front(c, y * CM + 0 * h, h), mat, width, thick, lift=.03, label=c.label + "_edge")


def soft_legs(o, V, wide=.75, hold=.12):
    """weights for things that hang round both legs: left and right blend softly over the middle, a share stays with the pelvis"""
    s = step(V[:, 1], -wide, wide)
    b, W = o.b, {}
    for sg, f in ((1, s), (-1, 1 - s)):
        Q = np.stack([V[:, 0], sg * np.maximum(V[:, 1] * sg, .55), V[:, 2]], 1)
        i = b.near(np.where(Q[:, 2:3] > 7.4, V, Q))
        for k, x in b.part.w.items():
            if k[1:] in ("Arm", "Forearm", "Hand", "Shoulder") or "Finger" in k or "Twist" in k:
                continue
            W[k] = W.get(k, 0) + x[i] * f
    h = hold * step(V[:, 2], 7.2, 5.2)
    for k in list(W):
        if k[1:] in ("Leg", "Shin", "Foot", "Toe1", "Toe"):
            W[k] = W[k] * (1 - h)
    t = sum(W.values())
    W["Pelvis"] = W.get("Pelvis", 0) + np.maximum(1 - t, 0)
    return {k: x for k, x in W.items() if np.max(x) > .004}


def soften(o, c, **kw):
    """gives a simulated skirt the weights of soft_legs (call it right after o.skirt)"""
    w = soft_legs(o, c.part.at["base"], **kw)
    c.part.w, c.kd = w, None
    for p in (o.layers[-1]["part"], o.env.layers[-1]):
        p.w = soft_legs(o, p.at["base"], **kw)
    o.env._part = None
    o.env.wt = None
    return c


def hemline(o, table):
    """a cut for cuts={...}: the lower edge at height table[angle] (degrees from the front; both sides alike, or signed angles)"""
    t = sorted((a, Z(h)) for a, h in table.items())
    both = t[0][0] >= 0
    x, y = [a for a, _ in t], [h for _, h in t]

    def fn(P):
        a = o.angle(P)
        return np.where(o.is_arm(P), -1, np.interp(np.abs(a) if both else a, x, y) - P[:, 2])
    return fn


def rag(o, hem, amp=5, seed=0, limb=None, t=None):
    """a cut for cuts={...}: torn lower edge, up to amp cm above the height hem"""
    zh = Z(hem)

    def fn(P):
        a = np.radians(o.angle(P))
        f = .5 + .5 * wob(a * 3, seed, 6, 1, 7) + .35 * np.maximum(0, wob(a * 9, seed + 1, 6, 1, 5))
        return np.where(o.is_arm(P), -1, zh + amp * CM * np.clip(f, 0, 1.3) - P[:, 2])
    return fn


def patches(o, c, n=3, mats=None, seed=0, z=("hip", "chest"), size=(5, 8)):
    """darned patches with visible stitches on the front and back of a garment"""
    r = RNG(seed)
    for i in range(n):
        y, h, w, l = r.uniform(-13, 13), r.uniform(Z(z[0]), Z(z[1])), r.uniform(*size), r.uniform(*size)
        m = S((mats or [c.part.mats[0]])[i % len(mats or [0])])
        k = r.uniform(-1.5, 1.5)
        o.flat(c, (y - w / 2 + k, y - w / 2 - k), (y + w / 2, y + w / 2 + k), h, h + l * CM, m, back=i % 2 == 1, lift=.06, thick=.12, rows=6)


def edge_fringe(o, c, edge="hem", length=5, mat=None, gap=.55, r=.12, side=None, knots=False, seed=0):
    """threads or tassels along a cut edge of c"""
    out = []
    for P, N, closed in c.edges(edge, side):
        out.append(o.fringe(P, length, S(mat or c.part.mats[0]), step_=gap, r=r, seed=seed, knots=knots))
    if out:
        g = join(out)
        g.w = o._from(c, g.v)
        o.layer(g, c.label + "_fringe", None, False, grow=False)
        return g


def fall(o, angle, z, length, width, prof, mat, edge=None, lift=.3, label="folds", sway=0.0, drop=(0, 0), wave=.5, seed=0, thick=.14, swing=.035, edge_w=.6, fringe=0.0, fringe_mat=None, turn=0.0, soft=True):
    """cloth that hangs straight down from (angle, z). width = (top, bottom); prof = [(place across 0..1, depth)] gives its folds; drop = cm the (right, left) lower corner hangs lower; edge: material of the two long borders.
    Used for kain pleats, aprons, sash ends, loincloth flaps"""
    n = max(8, int(length / 1.5))
    t = np.linspace(0, 1, n)
    pu, ph = np.array([p[0] for p in prof], float), np.array([p[1] for p in prof], float)
    w = np.broadcast_to(np.asarray(width, float), 2)
    w = (w[0] + (w[1] - w[0]) * t ** .8) * CM
    a = np.radians(angle)
    c = np.array([.35, 0])
    out, side = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    zz = Z(z) - t * length * CM
    mid = (sway * CM * t ** 1.3) + .2 * CM * wave * wob(t * 7, seed)
    u7 = np.linspace(-.5, .5, 7)
    R = np.full((n, 7), -9.0)
    tree = o.core.tree
    for i in range(n):
        for j in range(7):
            q = c + side * (mid[i] + u7[j] * w[i])
            h = tree.ray_cast((*(q + out * 5), zz[i]), (-out[0], -out[1], 0), 5)
            if h[0] is not None:
                R[i, j] = 5 - h[3]
    r = np.maximum(R, R.max(1, keepdims=True) - .45)
    for i in range(1, n):
        r[i] = np.maximum(r[i], r[i - 1] - swing)
    for _ in range(3):
        r[1:-1] = r[1:-1] * .5 + (r[:-2] + r[2:]) * .25
        r = np.maximum(r, np.where(R > -5, R, r))
    u = pu - .5
    rr = np.stack([np.interp(u, u7, q) for q in r])
    k = .55 + .45 * t[:, None]
    dep = (lift + ph[None] * k + wave * .4 * t[:, None] * (1 + wob(t[:, None] * 5 + u[None] * 3, seed + 3))) * CM
    off = mid[:, None] + u[None] * w[:, None]
    low = (drop[0] + (drop[1] - drop[0]) * pu)[None] * t[:, None] * CM
    V = np.concatenate([c + out * (rr + dep)[..., None] + side * off[..., None], (zz[:, None] - low)[..., None]], 2)
    real = np.concatenate([[0], np.cumsum(np.hypot(np.diff(pu) * w.mean() / CM, np.diff(ph)))]) * CM
    uv = np.stack(np.meshgrid(real, -t * length * CM), -1)
    m = S(mat)
    g = grid(V, mat=m, uv=uv)
    N = np.array([*out, 0])
    if (g.normals() @ N).sum() < 0:
        g = g.flip()
    if edge:
        k_ = len(pu) - 1
        j = np.arange(len(g.fs) - 1) % k_
        at = (real[:-1] + real[1:]) / 2
        g = g.mat(S(edge), (at[j] < edge_w * CM) | (at[j] > real[-1] - edge_w * CM))
    q = [thicken(g, thick * CM, 0)]
    if fringe:
        q.append(o.fringe(V[-1], fringe, S(fringe_mat or mat), N, seed=seed))
    q = join(q)
    q.w = soft_legs(o, q.v) if soft else o.weights(q, smooth=5).w
    o.layer(q, label, None, False, grow=False)
    return q


def band(o, P, width, mat, folds=5, depth=.8, closed=False, lift=.15, slant=.12, label="band", seed=0, taper=None, tight=12, thick=.2, grow=True):
    """a wide cloth laid in folds along points near the body: shoulder cloths, shawls, wide sashes over the chest. taper = [(share, factor), ...] of the width"""
    Q, N, T, W = o.lineup(P, lift * CM * 0 + lift, closed, tight)
    n, m = len(Q), folds * 7 + 1
    u, s = np.linspace(-.5, .5, m), np.arange(n) * .11
    r = RNG(seed + 9)
    e = np.sort(np.concatenate([[-.02, 1.02], np.linspace(0, 1, folds + 1)[1:-1] + r.uniform(-.3, .3, folds - 1) / folds]))
    v = u[None] + .5 + slant * wob(s, seed)[:, None] * np.sin(np.pi * (u + .5))[None] + .04 * wob(s[:, None] * 2 + u[None] * 6, seed + 1)
    i = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
    x = np.clip((v - e[i]) / (e[i + 1] - e[i]), 0, 1)
    f = r.uniform(.45, 1, len(e))[i] * np.sin(np.pi * x ** .7) ** .75 * np.clip((.5 - np.abs(u)) * folds * 1.8, 0, 1) ** .6
    w = width * CM * (1 + .10 * wob(s * .9, seed + 2)) * (1 if taper is None else np.interp(np.linspace(0, 1, n), *zip(*taper)))
    V = Q[:, None] + W[:, None] * (u[None] * w[:, None])[..., None]
    V = o.env.out(V.reshape(-1, 3), (lift + thick) * CM).reshape(V.shape)
    V = V + N[:, None] * (depth * CM * (.1 + .9 * f + .10 * wob(s[:, None] * 4 + u[None] * 9, seed + 3)))[..., None] * np.clip((.5 - np.abs(u)) * 12, 0, 1)[None, :, None]
    g = grid(V, mat=S(mat), wrap_rows=closed)
    if (g.normals() * np.repeat(N, m, 0)).sum() < 0:
        g = g.flip()
    p = o.weights(thicken(g, thick * CM, 0), smooth=4)
    o.layer(p, label, None, False, grow=o.weights(g, smooth=4) if grow else False)
    return p


def roll(o, P, r=3.4, mat="cotton #6b6a45", pinch=0.0, folds=4, closed=True, flat=.8, lift=.15, label="roll", seed=0, tie="rope #8a7a52"):
    """a filled tube of cloth along points near the body; pinch: cm between the strings that tie it into sausages"""
    Q, N, T, W = o.lineup(P, lift + r * flat * .75, closed)
    n, m = len(Q), 28
    s = np.arange(n) * .11 / CM
    k = 1.0
    if pinch:
        c = max(2, round(s[-1] / pinch))
        q = np.abs(np.sin(np.pi * c * np.arange(n) / n))
        k = .52 + .48 * np.clip(q * 2.6, 0, 1) ** .7
        at = [int(round(i * n / c)) % n for i in range(c)]
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    f = 1 + (.05 + .10 * (1 - np.broadcast_to(k, (n,))))[:, None] * np.sin(a[None] * (folds + 5) + 1.5 * wob(s * .08, seed)[:, None]) + .05 * wob(s[:, None] * .25 + a[None] * 2, seed + 1)
    R = r * CM * f * np.broadcast_to(k, (n,))[:, None] * (1 + .06 * wob(s * .1, seed + 2))[:, None]
    V = Q[:, None] + W[:, None] * (R * np.cos(a))[..., None] + N[:, None] * (R * np.sin(a) * flat)[..., None]
    g = grid(V, wrap=True, mat=S(mat), wrap_rows=closed, caps=not closed)
    if (g.normals()[:n * m] * (V.reshape(-1, 3) - np.repeat(Q, m, 0))).sum() < 0:
        g = g.flip()
    if pinch and tie:
        for i in at:
            g = g + tube(Q[i] + (V[i] - Q[i]) * 1.10, .28 * CM, 6, S(tie), closed=True, caps=False)
    g = o.weights(g, smooth=4)
    o.layer(g, label, None, False, grow=True)
    return g


def loop(o, side=1, low=-62, z=7.6, over=.92, width=8):
    """points of a taut loop from one shoulder (1 = left) to the other hip"""
    return o.sling(side, -abs(low) * side, Z(z), width, S("leather #4a2e1b"), over, wear=False)[1]


def knife(n, depth=.6, over=.35):
    """profile of n sharp pleats lying one over the other, for fall()"""
    q = [(0, 0)]
    for i in range(n):
        a, b = i / n, (i + 1) / n
        q += [(a + .12 / n, depth * .25), (b - .2 / n, depth * .85), (b - .03 / n, depth), (b + (0 if i == n - 1 else -over * .2 / n), depth * .55), (b, depth * .05)]
    return sorted(q, key=lambda p: p[0])


def soft_folds(n, depth=.7, m=8):
    """profile of n soft folds, for fall()"""
    x = np.linspace(0, 1, n * m + 1)
    return list(zip(x, depth * np.sin(np.pi * n * x) ** 2))


# ---------------------------------------------------------------- strips by the hundred: flax tags, cords, feathers, fur, strands
SHAPES = dict(tag=(3, (.75, 1, 1, .9, .7, .12), .16), leaf=(3, (.5, .9, 1, .8, .45, .03), .2), feather=(3, (.3, .85, 1, 1, .85, .25), .14), cord=(0, (1, 1, 1, 1, 1, .8), 0), strand=(0, (1.1, 1, 1, 1, 1, .95), 0), hair=(2, (.9, 1, .9, .7, .45, .05), 0))


def bunch(o, R, N, length, mats, shape="tag", width=1.0, rows=5, lift=(.15, .8), vary=.2, stray=.15, stiff=.55, seed=0, c=None, pick=None, cuts=None, seg=None, out=.0, label="tags", soft=False, sides=5, flip=0.0, add=True):
    """n strips hanging from the points R (normals N) over everything worn. shape: tag leaf feather cord strand hair; width in cm; lift = cm above the ground at root and tip; out: how much they stand out at the root;
    mats: list of materials, pick = number for each strip; cuts = shares along the strip where rows of points lie (one list, or one for each strip), seg(strip number, row) -> number of the material (bands on dyed strands); c: the cloth that carries them (weights)"""
    r = RNG(seed)
    n = len(R)
    k, prof, crease = SHAPES[shape]
    t = np.linspace(0, 1, rows + 1) if cuts is None else np.asarray(cuts, float)
    t = np.broadcast_to(t, (n, t.shape[-1]))                    # strip, row
    m_ = t.shape[1]
    L = np.broadcast_to(np.asarray(length, float), (n,)) * CM * (1 + vary * r.uniform(-1, 1, n))
    G = np.array([0, 0, -1.0])
    d = G - N * (N @ G)[:, None]
    flat = np.linalg.norm(d, axis=1, keepdims=True)
    rad = unit(np.stack([R[:, 0] - .1, R[:, 1], 0 * R[:, 0]], 1))
    d = unit(np.where(flat < .3, rad - N * (rad * N).sum(1, keepdims=True), d) + N * out + r.normal(0, stray, (n, 3)))
    P = R + N * lift[0] * CM
    V, M = [P], [N]
    own = 1 + .5 * r.uniform(-1, 1, n)
    for i in range(1, m_):
        P = P + d * (L * (t[:, i] - t[:, i - 1]))[:, None]
        C, m, dist = o.env.near(P)
        g = (lift[0] + (lift[1] - lift[0]) * t[:, i] ** 1.4 * own) * CM
        P = P + m * np.maximum(g - dist, 0)[:, None]
        d = unit(unit(P - V[-1]) * stiff + G * (1 - stiff) + r.normal(0, stray * .25, (n, 3)))
        V.append(P), M.append(unit(M[-1] * .5 + m * .5))
    V, M = np.stack(V, 1), np.stack(M, 1)                       # strip, row, 3
    T = unit(np.gradient(V, axis=1))
    B = unit(np.cross(M, T))
    A = np.cross(T, B)
    if flip:                                                    # turned a little round their own length
        q = (r.normal(0, flip, n))[:, None, None]
        B, A = B * np.cos(q) + A * np.sin(q), A * np.cos(q) - B * np.sin(q)
    w = np.broadcast_to(np.asarray(width, float), (n,))[:, None] * np.interp(t, np.linspace(0, 1, 6), prof) * CM / 2
    if k == 0:
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        X = V[:, :, None] + (B[:, :, None] * np.cos(a)[:, None] + A[:, :, None] * np.sin(a)[:, None]) * w[..., None, None]
        k, wrap = sides, True
    else:
        u = np.linspace(-1, 1, k)
        X = V[:, :, None] + (B[:, :, None] * u[:, None] + A[:, :, None] * (crease * (1 - np.abs(u)))[:, None]) * w[..., None, None]
        wrap = False
    i, j, s = np.meshgrid(np.arange(m_ - 1), np.arange(k if wrap else k - 1), np.arange(n), indexing="ij")
    i, j, s = i.ravel(), j.ravel(), s.ravel()
    at = lambda i, j: s * m_ * k + i * k + j % k
    faces = np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], 1)
    if shape == "feather":
        uv = lambda i, j: np.stack([t[s, i], j / (k - 1) * 2 - 1], 1)
    else:
        uv = lambda i, j: np.stack([(j * .3 + s * .37) * CM, -t[s, i] * L[s] + s * .213], 1)
    p = Part(X.reshape(-1, 3), faces, uv=np.stack([uv(i, j), uv(i + 1, j), uv(i + 1, j + 1), uv(i, j + 1)], 1).reshape(-1, 2), mat="linen")
    if (p.normals() * (M[:, :, None].repeat(k, 2)).reshape(-1, 3)).sum() < 0 and not wrap or wrap and (p.normals() * (X - V[:, :, None]).reshape(-1, 3)).sum() < 0:
        p = p.flip()
    mats = [S(m) for m in ([mats] if isinstance(mats, str) else mats)]
    p.mats = list(mats)
    p.mi = np.asarray(seg(s, i) if seg else (np.zeros(n, int) if pick is None else np.asarray(pick, int))[s], int) % len(mats)
    p.w = soft_legs(o, p.v, hold=.2) if soft else o._from(c, p.v) if c is not None else o.weights(p, smooth=0).w
    if add:
        o.layer(p, label, None, False, grow=False)
    return p


def from_edge(c, edge="neck", more=()):
    """distance along the cloth from one of its cut edges, for every point of c.part (units)"""
    p = c.part
    B = p.at["base"]
    d = np.full(len(B), 1e3)
    for e in (edge, *more):
        d[np.abs(c.cuts[e](B)) < .035] = 0
    if d.min() > 0:
        d[np.abs(c.cuts[edge](B)).argmin()] = 0
    st, b = neighbours(p)
    a = np.repeat(np.arange(len(st)), np.diff(np.concatenate([st, [len(b)]])))
    l = np.linalg.norm(B[a] - B[b], axis=1)
    for _ in range(600):
        q = np.minimum.reduceat(d[b] + l, st)
        if (q >= d - 1e-6).all():
            break
        d = np.minimum(d, q)
    return d


def roots(c, row=4.0, gap=2.0, start=1.0, end=None, edge="neck", jitter=.35, seed=0, keep=None, turn=.5, dist=None):
    """places in rows over a cloth, counted from an edge: row = cm between the rows, gap = cm in the row. keep(base points) -> bool. Returns points and normals on the draped cloth, base places, row numbers"""
    r = RNG(seed)
    d = (from_edge(c, edge) if dist is None else dist) / CM
    B, N, V = c.part.at["base"], c.part.normals(), c.part.v
    top = d[d < 900].max() if end is None else end
    ids, rn = [], []
    for k, s in enumerate(np.arange(start, top, row)):
        i = np.nonzero(np.abs(d - s) < .75)[0]
        if len(i) < 3:
            continue
        i = i[np.argsort(np.arctan2(B[i, 1], B[i, 0] - .12))]
        a = np.arctan2(B[i, 1], B[i, 0] - .12)
        rr = np.hypot(B[i, 1], B[i, 0] - .12)
        l = np.concatenate([[0], np.cumsum(np.diff(a) * (rr[1:] + rr[:-1]) / 2)]) / CM
        want = np.arange((k % 2) * gap * turn + gap * .3, l[-1], gap)
        want = want + r.uniform(-jitter, jitter, len(want)) * gap
        j = np.clip(np.searchsorted(l, want), 0, len(i) - 1)
        ok = np.abs(l[j] - want) < gap
        q = i[j[ok]]
        q = q[np.sort(np.unique(q, return_index=True)[1])]
        ids.append(q), rn.append(np.full(len(q), k))
    ids, rn = np.concatenate(ids), np.concatenate(rn)
    if keep is not None:
        m = keep(B[ids])
        ids, rn = ids[m], rn[m]
    return V[ids], unit(N[ids]), B[ids], rn


# ================================================================ for all three lands
CUTS = dict(wide=dict(length=.93, ease={0: 3, .3: 5, .6: 6.5, 1: 8}, crotch=6, full=(1.06, 1.12)), calf=dict(length=.76, ease={0: 3, .3: 5, .6: 6.5, .8: 7.5}, crotch=6, full=(1.06, 1.12)),
            knee=dict(length=.56, ease={0: 2.5, .25: 4, .56: 5}, crotch=3, full=(1.06, 1.10)), shorts=dict(length=.40, ease={0: 2.5, .25: 4.5, .42: 5.5}, crotch=2, full=(1.06, 1.10)),
            straight=dict(length=.95, ease={0: 2.2, .3: 3, .6: 3.2, 1: 4}, crotch=2, full=(1.05, 1.08)), slim=dict(length=.93, ease={0: 2, .3: 2, .6: 2, 1: 1.6}, crotch=1, full=(1.04, 1.07)),
            tucked=dict(length=.64, ease={0: 2.5, .3: 4, .5: 3.2}, crotch=3, full=(1.06, 1.12), tuck=.565), breeches=dict(length=.58, ease={0: 2.2, .25: 2.6, .46: 2.2, .58: 1.0}, full=(1.06, 1.10)))


def trousers(o, mat="cotton #ddd7c8", cut="wide", trim=None, trim_w=2.0, roll=0, stripe=None, band=False, label="trousers", **kw):
    """cut: wide calf knee shorts straight slim tucked (into leg wraps, boots) breeches; any value of o.legs can be given too (length, ease, crotch ...).
    trim: border at the lower edge; roll: cm of a turned-up roll; stripe: material of a side stripe; band: waistband shown (bare chest)"""
    m = S(mat)
    d = {**dict(pins=("waist",) if cut not in ("tucked", "breeches") else ("waist", "ends")), **CUTS[cut], **kw}
    ready(o)
    if stripe:
        d["areas"] = [(o.stripe(2.5), S(stripe)), *d.get("areas", ())]
    c = o.legs(label, m, fabric=d.pop("fabric", F(mat)), **d)
    if roll:
        o.trim(c, "ends", m, roll, inset=-.3, thick=.55, fold=False)
        o.trim(c, "ends", m, roll * .8, inset=.2, thick=.95, fold=False)
    if trim:
        o.trim(c, "ends", S(trim), trim_w, inset=.2, thick=.16)
    if band:
        o.trim(c, "waist", m if band is True else S(band), 4, inset=-.1, thick=.3)
    return c


def leg_wraps(o, mat="cotton #252c48", t=(.55, .985), turns=8, ties=RED, thick=.28, **kw):
    """xa cap, puttees: cloth wound round the calves; ties: colour of the bands below the knee and at the ankle"""
    p = o.puttees(S(mat), t, turns, thick, **kw)
    if ties:
        for b in ("LLeg", "RLeg"):
            o.band(b, t[0] + .02, 1.6, S(ties), label="ties")
            o.band(b, t[1] - .03, 1.2, S(ties), label="ties")
    return p


def sash(o, mat="silk #9c1f1c", z=None, height=8, ends=(38, 30), at=4, width=9, folds=4, fringe=0, fringe_mat=None, knot=True, depth=.6, taut=.85, bow=False, seed=0, tilt=1.0):
    """a cloth belt wound round the waist, knotted at angle `at` (4 = in front, 70 = on the left hip), with hanging ends (cm, two or one). Returns (sash, ends)"""
    m = S(mat)
    z = Z("waist") - .12 if z is None else Z(z)
    s = o.sash(z, height, m, folds=folds, depth=depth, taut=taut, tilt=tilt, seed=seed)
    ends = (ends,) if np.isscalar(ends) else ends
    z1 = z - np.cos(np.radians(at)) * tilt * CM * .5
    out = []
    for i, l in enumerate(ends):
        if l:
            out.append(fall(o, at + (i * 2 - 1) * width * .28 if len(ends) > 1 else at, z1 - .02, l, (width * .5, width * (1.0 - .12 * i)), soft_folds(2 + i % 2, .75), m, lift=.35 + .4 * (1 - i), label="sash", sway=(-2, 2.5)[i % 2], drop=((3, -2), (-2, 3))[i % 2], fringe=fringe, fringe_mat=fringe_mat, seed=seed + i * 3))
    if knot:
        o.knot(at, z1, height * .62 + 1, m, seed=seed, turn=12)
        if bow:
            for sg in (1, -1):
                o.knot(at + sg * 7, z1 + .05, height * .5, m, seed=seed + 5, turn=sg * 70)
    return s, out


def shirt(o, mat="cotton #cfc6b0", hem="hip", sleeve=.96, collar=(3, 6), open_=0, buttons=6, button="bone", pockets=0, flap=5, roll=0, tucked=False, ease=None, arm=None, placket=True, front=True, neck=7.2, label="shirt", full=(1.10, 1.16, 1.10), **kw):
    """European cut: shirts, work jackets, field shirts. sleeve .96 long, .45 short; roll: sleeves rolled up, cm of the roll; collar=(stand, fall) or None (band only: (3, 0)); open_: cm the neck stands open;
    pockets: 0, 1, 2 on the chest, 4 with two below; tucked: ends in the trousers; front=False: a pullover shirt with a short slit"""
    m, short = S(mat), sleeve < .6
    if tucked:
        hem = max(Z(hem), 7.35)
    arm = arm or ((3, 4, 4.5) if short else (3, 3, 1.8))
    g = shut(Z(hem) + .35, hem, .8) if front and not tucked else None
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=0 if tucked else 2, ease=ease or dict(chest=2.8, waist=3 if not tucked else 2.2, hip=2.6), straight=.7, sleeve=sleeve, arm=arm, neck=(neck, open_ * 1.3), front=g, full=full, cinch=("waist",) if tucked else (), **kw)
    if collar:
        stand(o, c, collar[0], fall=collar[1], point=1.6 if collar[1] else 0, spread=.9, open_=0)
    if placket:
        z1 = Z(hem) + .1 if front else 9.55
        o.flat(c, -.4, 2.6, z1, 10.62 - open_ * CM * 1.3, m, lift=.05, thick=.14)
        o.row(c, 1.1, 10.55 - open_ * CM * 1.3, z1 + .22, buttons if front else 3, S(button), .55, kind="flat")
    for s in (1, -1):
        if pockets and not (pockets == 1 and s < 0):
            o.pocket(c, s * 8.3, 9.62, 11, 12.5, flap, button=S(button) if flap else None, point=1.0, swell=.5)
        if pockets > 2:
            o.pocket(c, s * 9.5, 7.75, 14, 14, flap, button=S(button) if flap else None, swell=1.0)
    if roll:
        o.trim(c, "cuff", m, roll, inset=-.25, thick=.5, fold=False)
        o.trim(c, "cuff", m, roll * .75, inset=.2, thick=.85, fold=False)
    elif not short and collar:
        o.cuffs(c, 5, m, out=.05, flare=.02)
    return c


def waistcoat(o, mat="wool #3a3430", back="cotton #2a2622", open_=(2.0, 7), v=20, buttons=5, button="horn", pockets=True, collar=True, chain=None, hem=7.45, ease=None, label="waistcoat", trim=None, buttoned=False, **kw):
    """European waistcoat, 1840-1910, e.g. worn open over the bare chest. open_ = half gap in cm at the chest and at the hem; buttoned=True closes it below the V (v cm deep); back: cheaper cloth behind"""
    m = S(mat)
    zv = 10.75 - v * CM
    fr = [("neck", 6), (zv, .05), (Z(hem) + .25, .05), (Z(hem), 1.6)] if buttoned else [("neck", 6.5), (zv, open_[0]), ("waist", (open_[0] + open_[1]) / 2), (Z(hem), open_[1])]
    c = top(o, label, m, fabric="wool", hem=hem, flare=1, ease=ease or dict(chest=1.6, waist=1.5, hip=2), straight=.35, sleeve=None, neck=(8.2, 0), front=fr, full=(1.03, 1, 1.05), armhole=-2.2, cuts=dict(tail=hemline(o, {0: Z(hem) - .1, 25: Z(hem), 60: Z(hem) + .18, 180: Z(hem) + .15})),
              areas=[(lambda P: 88 * np.pi / 180 - np.abs(np.radians(o.angle(P))), S(back))] if back else (), **kw)
    for e in ("front", "armhole", "tail"):
        o.trim(c, e, S(trim) if trim else m, .7 if not trim else 1.1, inset=.05, thick=.12)
    if collar:
        for s in (1, -1):
            a = np.interp(zv, [7, 9.5], [open_[1], open_[0]]) if not buttoned else .3
            o.flat(c, (s * (a + .3), s * 6.8), (s * (a + 1.6), s * 11.0), zv + .1, 10.35, m, lift=.12, thick=.3)
    if buttons:
        z0, z1 = zv - .08, Z(hem) + .35
        o.row(c, 1.2 if buttoned else (open_[0] + 1.6, open_[1] * .9 + 1.6), z0, z1, buttons, S(button), .7, kind="flat")
        if not buttoned:                                        # buttonholes on the other side
            for t in np.linspace(0, 1, buttons):
                y, z = -(open_[0] + 1.0 + (open_[1] * .9 - open_[0]) * t), z0 + (z1 - z0) * t
                o.lace(c, o.front(c, np.array([y, y - 1.0, y - 2.0]) * CM, z), "wool #1a1614", .35, .1)
    if pockets:
        for s in (1, -1):
            o.flat(c, s * 6.5, s * 16, 7.95, 8.12, m, lift=.08, thick=.2, slant=-s * 1.0)
            o.flat(c, s * 7, s * 14, 9.05, 9.18, m, lift=.08, thick=.2) if s > 0 else None
    if chain:
        B = o.front(c, np.linspace(open_[0] + 1.5, 9, 9) * CM, 8.35 - .12 * np.sin(np.linspace(0, np.pi, 9)))
        o.lace(c, B, S(chain), .35, .25)
    return c


def jacket(o, mat="wool #2a2c33", hem="hip", collar=(3.5, 6), front=((0, 1), (0, 2)), buttons=5, button="horn", pockets=2, trim=None, cuffs=None, ease=None, sleeve=.95, arm=(2.2, 2.6, 2.4), label="jacket", vents=(), lapels=0, open_=False, flare=3, **kw):
    """plain wool jacket: coatee, reefer, frock coat (hem="thigh"), uniform tunic. open_: worn open; lapels: cm wide; collar=(stand, fall); cuffs: material of turned-back cuffs; trim: edging"""
    m = S(mat)
    fr = [("neck", 1.5), ("chest", 3.5), ("waist", 6), (Z(hem), 9)] if open_ else shut(Z(hem) + .5, hem, .9)
    c = top(o, label, m, fabric=F(mat, "wool"), hem=hem, flare=flare, ease=ease or dict(chest=2.2, waist=2.4, hip=3), straight=.4, sleeve=sleeve, arm=arm, neck=(7.4, 0), front=fr, vents=vents, full=(1.05, 1.09, 1.1), slack=(1.0, 1.06), **kw)
    if collar:
        stand(o, c, collar[0], fall=collar[1], point=1.0 if collar[1] else 0, spread=1.0)
    for s in (1, -1):
        if lapels:
            o.flat(c, (s * (5 if open_ else .4), s * (5 + lapels if open_ else 1.2)), (s * (2.4 if open_ else .4), s * (2.4 + lapels)), 8.7, 10.45, m, lift=.12, thick=.35)
        if pockets:
            o.pocket(c, s * 12.5, 7.95, 14, 13, 5, button=None, swell=.6)
    if not open_:
        front_edge(o, c, m, hem, 10.62 if not lapels else 9.0, width=3.0, y=.6, thick=.26)
    if buttons:
        o.row(c, 1.0 if not open_ else (2.5 + lapels, 7), 10.3 if not lapels else 9.0, Z(hem) + .5, buttons, S(button), .8)
    if cuffs:
        o.cuffs(c, 8, S(cuffs), buttons=2, button=S(button))
    if trim:
        for e in ("front", "hem", "neck"):
            o.trim(c, e, S(trim), .9, inset=.1)
    return c


def neck_scarf(o, mat="ran", ends=(34, 26), z=(10.9, 11.5), folds=3, fringe=3, at=6, width=11, seed=0, back=False, depth=.75):
    """scarf wound once round the neck, both ends hanging down in front (back=True: one behind): khan ran and others"""
    m = S(mat)
    o.neckcloth(z, m, folds, depth, lift=.3, label="scarf", seed=seed)
    a = np.linspace(-180, 180, 42, endpoint=False)
    r = np.radians(a)
    P = np.stack([.1 + .78 * np.cos(r) - .02, .92 * np.sin(r), 10.72 - .16 * np.cos(r) + .1 * np.abs(np.sin(r))], 1)
    o.bundle(P, m, 2.6, folds=5, closed=True, label="scarf", seed=seed)
    for i, l in enumerate(ends):
        if l:
            q = 180 if back and i else at * (1 if i else -1) * 1.4
            fall(o, q, 10.42 + .08 * i, l, (width * .55, width), soft_folds(3, .6), m, lift=.5 + .3 * i, label="scarf", fringe=fringe, sway=(-3, 3)[i % 2], seed=seed + i, soft=False, drop=((1, -1), (-1, 1))[i % 2])


def pouch(w=5, d=2.2, h=6, m="leather #3a2314", flap=.62, metal="brass", stitched=True):
    """leather pouch with a rounded flap and a stud; back on x = 0, looking +X (cm)"""
    m = S(m)
    p = body_box(w, d, h, m, .5).move(d / 2, 0, 0)
    y = np.linspace(-1, 1, 11)
    prof = path([(.05, h / 2 - .1), (d * .35, h / 2 + .28), (d * .8, h / 2 + .22), (d + .22, h / 2 - .35), (d + .30, h / 2 - h * flap * .55), (d + .22, h / 2 - h * flap)], 14)
    t = np.linspace(0, 1, 14)
    k = np.where(t > .72, np.sqrt(np.clip(1 - ((t - .72) / .30) ** 2, 0, 1)) * .55 + .45, 1)
    V = np.stack([np.stack([0 * y + x + .10 * (1 - y ** 2) * min(1, i / 5), y * (w / 2 + .18) * q, 0 * y + z], 1) for i, ((x, z), q) in enumerate(zip(prof, k))])
    g = grid(V, mat=m)
    g = g if g.normals()[:, 0].sum() > 0 else g.flip()
    p = p + thicken(g, .22, 0)
    e = h / 2 - h * flap + .7 * min(1, h / 6)
    if metal:
        p = p + lathe([(.42, 0), (.44, .12), (.3, .3), (0, .36)], 14, metal).rot("y", 90).move(d + .5, 0, e)
    if stitched:                                                # a raised seam along the flap
        L = np.concatenate([V[3:, 1], V[-1, 2:-2], V[3:, -2][::-1]])
        p = p + tube(path(L + (.24, 0, 0), 40), .06, 5, "leather #8a6a48")
    return p


def buckle(w=5, h=5, metal="brass", bar=.45):
    """frame buckle with a tongue, back on x = 0 (cm)"""
    q = bar / 2
    P = [(q, -w / 2, -h / 2), (q, w / 2, -h / 2), (q, w / 2, h / 2), (q, -w / 2, h / 2)]
    P = np.concatenate([np.linspace(P[i], P[(i + 1) % 4], 6, endpoint=False) for i in range(4)])
    return tube(P, q, 8, metal, closed=True, caps=False) + tube([(q * 2, -w / 2, 0), (q * 2.4, 0, 0), (q * 1.6, w / 2 + .2, 0)], q * .7, 7, metal)


def bandolier(o, side=1, mat="leather #4a2e1b", box_mat="leather #35200f", n=0, box=True, z=7.3, low=-85, width=5, metal="brass", label="bandolier", size=(4.6, 2.0, 5.6), start=.05, buckle_=True):
    """cross-belt with a cartridge box at the hip (box) and, with n > 0, n small cartridge pouches (hamanu) down the chest. side 1 = over the left shoulder; size: width, depth, height of a pouch in cm"""
    p, P, N = o.sling(side, -abs(low) * side, z, width, S(mat), label=label)
    if n:
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM
        o.string(pouch(*size, box_mat, metal=metal).scale(CM), P, N, n, start, start + (n - 1) * (size[0] + .9) / L, label=label)
    if box:
        o.put(pouch(17, 5.5, 12, box_mat, .78, metal).scale(CM), -abs(low) * side, z + .05, label=label, lift=.4)
    if buckle_ and not n:
        i = int(np.argmin(np.linalg.norm(P - np.array([1.2, .15 * side, 9.35]), axis=1)))
        T = unit(P[(i + 1) % len(P)] - P[i - 1])
        o.put(buckle(width + .8, 4.5, metal).scale(CM), at=P[i], turn=np.degrees(np.arctan2(T[1], T[2])) * -1, label=label, lift=.35, upright=0)
    return P, N


def cartridge_block(w=26, h=6.0, d=4.4, n=18, full=1.0, R=17, wood="wood #6b4528 wear=.5", mat="leather #5a3b26", paper="linen #d9cfb4", seed=0):
    """the curved wooden block of a Maori cartridge belt, bored for n paper cartridges in two rows, its leather flap folded back behind them. full: share of the holes filled; R: curve (cm). Back on x = 0 (cm)"""
    r, a = RNG(seed), w / 2 / R
    arc = lambda x, t, z: np.stack([(R + x) * np.cos(t) - R, (R + x) * np.sin(t), z + 0 * t], -1)
    c = np.radians(np.arange(0, 360, 30) + 15)
    q = np.stack([np.clip(np.cos(c) * 9, -1, 1) * (d / 2 - .45) + np.cos(c) * .45 + d / 2, np.clip(np.sin(c) * 9, -1, 1) * (h / 2 - .45) + np.sin(c) * .45], 1)
    t = np.linspace(-a, a, 27)
    k = np.sqrt(np.clip(1 - np.clip((np.abs(t) - a + .8 / R) / (.8 / R), 0, 1) ** 2 * .75, 0, 1))
    p = grid(np.stack([np.stack([arc(d / 2 + (x - d / 2) * j, u, z * j) for x, z in q]) for u, j in zip(t, k)]), wrap=True, caps=True, mat=S(wood))
    p = p if (p.normals() * (p.v - p.v.mean(0)))[:, 2].sum() > 0 else p.flip()
    m = (n + 1) // 2
    for i in range(n):
        row = i % 2
        u, x = a * .88 * ((i // 2 + .25 + .5 * row) / m * 2 - 1), d * (.72 if row else .28)
        P = arc(x, u, h / 2)
        if r.uniform() < full:                                  # paper folded over at the top
            e = lathe([(.80, -.8), (.80, .9), (.74, 1.35), (.45, 1.62), (0, 1.66)], 10, S(paper)).scale(1, 1, r.uniform(.8, 1.15)).rot("x", r.uniform(-4, 4)).rot("y", r.uniform(-4, 4))
            p = p + (e + box(1.15, .30, .22, S(paper)).bevel(.08, 1).rot("z", r.uniform(0, 180)).move(0, 0, 1.55)).move(*P)
        else:
            p = p + cyl(.80, .06, 12, "leather #14100c").move(*(P + (0, 0, .0)))
    y = np.linspace(-a * .97, a * .97, 15)                      # the flap, standing up behind the cartridges
    V = np.stack([arc(-.15 + .10 * g * g * (1 + .8 * wob(y * 9, seed)), y, h / 2 - 1.2 + g * 5.4 - .8 * g * (np.abs(y) / a) ** 6) for g in np.linspace(0, 1, 6)])
    p = p + thicken(grid(V, mat=S(mat)), .3, 0)
    V = np.stack([arc(x, y, z) for x, z in ((d * .25, -h / 2 - .22), (d * .9, -h / 2 - .16), (d + .18, -h / 2 + .3), (d + .16, -h / 2 + 2.3))])
    g = grid(V, mat=S(mat))
    p = p + thicken(g if g.normals()[-15:, 0].sum() > 0 else g.flip(), .25, 0)
    for u in np.linspace(-a * .92, a * .92, 13):                # brass tacks hold the leather
        p = p + ball(.28, "brass", 8).scale(.5, 1, 1).move(*arc(d + .34, u, -h / 2 + 1.9))
    return p


def hamanu(o, side=0, at=0, z=None, h=None, mat="leather #5a3b26", wood="wood #6b4528 wear=.5", n=18, full=1.0, width=5.0, w=26, low=-72, seed=0, label="hamanu"):
    """Maori cartridge belt of 1820-1870: leather belt with a curved wooden block full of paper cartridges. side 0: round the waist (at = angle of the block, z = height), 1 / -1: over the left / right shoulder with the block on the breast (h = its height: 9.2 alone, 8.5 for two crossed belts); full: share of the holes that are still filled"""
    b = cartridge_block(w, n=n, full=full, R=17 if not side else 24, wood=wood, mat=mat, seed=seed).scale(CM)
    if not side:
        z = 7.85 if z is None else Z(z)
        p, P, N = o.belt(z, width, S(mat), label=label)
        o.put(b, at, z, label=label, lift=.3, upright=.9)
        return P, N
    p, P, N = o.sling(side, -abs(low) * side, 7.5 if z is None else Z(z), width, S(mat), label=label)
    f = np.where(P[:, 0] > .3)[0]
    i = f[np.abs(P[f, 2] - (h or 9.2)).argmin()]
    T = P[(i + 2) % len(P)] - P[i - 2]
    T = T * np.sign(T[1])
    o.put(b, at=P[i], turn=np.degrees(np.arctan2(T[2], T[1])), label=label, lift=.35, upright=.3)
    return P, N


def body_box(w, d, h, m, r=.45):
    """a leather box, w wide (y), d deep (x), h high (z), in cm, with soft edges"""
    return box(d, w, h, m).bevel(min(r, d * .35, h * .3), 3)


# ================================================================ Vietnam
def right_closing(o, c, hem, mat, button="brass", n=5, r=.6, edge=1.3, loops=True, mirror=1):
    """the curved front edge of the five-panel tunic: from the collar over the right breast to the armpit and down the right side, with buttons"""
    y = np.array([-.5, -3.0, -7.0, -11.0, -14.0, -15.6, -16.2, -16.6, -16.8]) * mirror
    z = np.array([10.72, 10.62, 10.36, 10.0, 9.55, 9.0, 8.2, 7.5, 6.9])
    zh = Z(hem) + .12
    k = z > zh
    B = o.front(c, np.append(y[k], y[k][-1]) * CM, np.append(z[k], zh))
    P = path(B, 60)
    o.lace(c, P, mat, edge, .28, lift=.02, label=c.label + "_edge")
    at = [(-2.2, 10.66), (-7.4, 10.32), (-13.9, 9.6), (-15.7, 8.85), (-16.2, 8.1)][:n]
    B = np.concatenate([o.front(c, [a * CM * mirror], [h]) for a, h in at])
    if loops:
        for (a, h), q in zip(at, B):
            o.lace(c, o.front(c, np.array([a + 2.2, a + .8, a - .6]) * CM * mirror, np.array([h + .02, h, h - .01])), mat, .5, .28, lift=.25, label=c.label + "_edge")
    o.buttons(c, B, S(button), r, lift=.35, kind="knot" if S(button).split()[0] not in ("brass", "gold", "silver") else "dome")


def ngu_than(o, mat="cotton #1d1c21", hem="knee", collar=3.2, sleeve=.97, arm=(2.6, 2.6, 1.2), ease=None, flare=8, trim=None, button="brass", full=(1.10, 1.15, 1.25), seams=True, inner="cotton #e4dfd2", label="tunic", vents=True, cuffs=None, **kw):
    """ao ngu than, the five-panel tunic: standing collar, closed over the right breast with five buttons, slit at both sides. hem: knee (gentry), thigh or 6.5 (soldiers, workers); trim: coloured border; arm: wide sleeves with (3, 5, 9); cuffs: coloured cuffs"""
    m = S(mat)
    v = [(94, "navel", 3), (-94, "navel", 3)] if vents and Z(hem) < 7 else []
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=flare, ease=ease or dict(chest=2.6, waist=4.2, hip=5.5), straight=.9, sleeve=sleeve, arm=arm, neck=(6.4, 0), vents=v, full=full, slack=(1.01, 1.06), **kw)
    if inner:
        stand(o, c, collar + .5, mat=S(inner), thick=.15, lean=.16, label=label + "_inner")
    stand(o, c, collar, mat=m, thick=.32, lean=.06)
    if seams:
        z = np.linspace(10.55, Z(hem) + .15, 24)
        o.lace(c, o.front(c, 0 * z, z), m, .55, .07, lift=.0, label=label + "_edge")
        o.lace(c, o.front(c, 0 * z, z, True), m, .55, .07, lift=.0, label=label + "_edge")
    right_closing(o, c, hem, S(trim) if trim else m, button, edge=2.2 if trim else 1.3)
    if trim:
        for e in ("hem", "vent0", "vent1", "cuff"):
            o.trim(c, e, S(trim), 2.6, inset=.1) if e in c.cuts else None
    if cuffs:
        o.cuffs(c, 8, S(cuffs), out=.15, flare=.1)
    return c


def giao_linh(o, mat="cotton #8f1f1c", hem="thigh", band="cotton #2a2320", band_w=4.5, inner="cotton #e4dfd2", v=10, sleeve=.95, arm=(3, 4, 5), ease=None, flare=6, trim=None, trim_w=3, full=(1.10, 1.16, 1.2), vents=True, cinch=("waist",), side=-1, label="robe", **kw):
    """ao giao linh: collar bands crossed in front, the left side over the right, tied under the right arm. For robes hem="shin", for soldiers "thigh" or "hip". band: collar material, inner: white undercollar, side=1 closes on the left"""
    m, b = S(mat), S(band or mat)
    if inner:                                                   # the crossed edge of a shirt below
        for s in (1, -1):
            P = [(-.55, .62 * s, 11.0), (-.05, .78 * s, 11.0), (.62, .56 * s, 10.72), (1.0, .18 * s, 10.25), (1.12, -.25 * s, 9.85)]
            o.lay(P, 5.5, S(inner), .2, lift=.1, label=label + "_inner")
    vt = [(94, 7.4, 3), (-94, 7.4, 3)] if vents and Z(hem) < 6.6 else []
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=flare, ease=ease or dict(chest=2.6, waist=2.8, hip=4), straight=.7, sleeve=sleeve, arm=arm, neck=(7.6, v), vents=vt, full=full, slack=(1.02, 1.07), cinch=cinch, **kw)
    o.trim(c, "neck", b, band_w, inset=0, thick=.28)
    zb = 10.75 - v * CM
    y = np.linspace(2.0, -15, 18)
    z = zb + .1 + (y - 2.0) * CM * v / (7.6 * .92) * .78
    o.lace(c, o.front(c, y * CM * -side, z), b, band_w, .3, lift=.1, label=label + "_trim")
    zh = Z(hem) + .1
    if z[-1] > zh:
        h = np.linspace(z[-1], zh, 12)
        o.lace(c, o.front(c, (-15 + 0 * h) * CM * -side, h), m if not trim else S(trim), 1.0 if not trim else trim_w, .2, lift=.02, label=label + "_trim")
    for a in (-1, 1):                                           # ribbons tied at the side
        q = o.front(c, np.array([-14.5, -14.5 - a, -14.7 - a * 2.0]) * CM * -side, np.array([z[-1] + .05, z[-1] - .35, z[-1] - .85]))
        o.lace(c, q, b, 1.1, .16, lift=.3, label=label + "_trim")
    if trim:
        for e in ("hem", "cuff", "vent0", "vent1"):
            o.trim(c, e, S(trim), trim_w, inset=.1) if e in c.cuts else None
    return c


def soldier_frock(o, mat="cotton #2a3a66", border=RED, border_w=4.5, hem="thigh", sleeve=.5, open_=(1.2, 3), arm=(4, 6, 7), badge="勇", badge_r=8.0, neck=7.6, ease=None, label="frock", back=True, ties=3, **kw):
    """ao nep, ao dau: the soldier's frock of the Nguyen, worn over the tunic: open in front, wide coloured borders, short wide sleeves (None = none), a round badge with characters on chest and back (badge=None: without)"""
    m, b = S(mat), S(border)
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=7, ease=ease or dict(chest=3.2, waist=4, hip=5), straight=.9, sleeve=sleeve, arm=arm, neck=(neck, 0), front=[("neck", open_[0]), ("waist", open_[0]), (Z(hem), open_[1])], vents=[(94, "hip", 2.5), (-94, "hip", 2.5)] if Z(hem) < 6.6 else [], full=(1.06, 1.1, 1.16), **kw)
    for e, w in (("front", border_w), ("hem", border_w), ("neck", border_w * .7), ("cuff", border_w * .9), ("armhole", border_w * .7), ("vent0", border_w * .7), ("vent1", border_w * .7)):
        if e in c.cuts:
            o.trim(c, e, b, w, inset=.1, thick=.2)
    for i in range(ties):
        z = 9.95 - i * .62
        for s in (1, -1):
            o.lace(c, o.front(c, np.array([open_[0] * .2, open_[0] + 1.5, open_[0] + border_w]) * CM * s, z), b, .8, .25, lift=.3, label=label + "_trim")
        o.buttons(c, o.front(c, [0.6 * CM], [z]), b, .7, lift=.35, kind="knot")
    if badge:
        chest_badge(o, c, badge, badge_r, y=0 if open_[0] < .5 else 9.0, z=9.2 if open_[0] < .5 else 9.25, size=1 if open_[0] < .5 else .8, ring=border)
        if back:
            chest_badge(o, c, badge, badge_r, back=True, ring=border)
    return c


def chest_badge(o, c, text="勇", r=8.0, y=0.0, z=9.2, back=False, ground=WHITE, ring=RED, ink="#1a1614", size=1.0):
    """round cloth badge sewn on garment c; text: characters from HAN (勇 brave, 兵 soldier, 南 south, 奮 zeal), one or two"""
    r = r * size
    m = S("badge text=%s ground=%s ring=%s ink=%s" % (text, ground, scol(ring), ink))
    q, a = np.linspace(0, 1, 9)[:, None], np.linspace(0, 2 * np.pi, 49)[None]
    s = -1 if back else 1
    B = o.front(c, (y + r * q * np.cos(a)) * CM * 1.0, z + r * q * np.sin(a) * CM, back)
    p = o.panel(c, B, m, lift=.10, thick=.16)
    P = p.at["base"]
    p.uv = np.stack([s * (P[:, 1] / CM - y) / r / 2 + .5, (P[:, 2] - z) / CM / r / 2 + .5], 1)[p.lv]
    p.uv[:, 0] = 1 - p.uv[:, 0]                                 # seen from outside the wearer's left is on the right
    return p


def scol(m):
    """the first colour in a material text"""
    return next((w for w in m.split() if w[0] == "#"), RED)


def ba_ba(o, mat="cotton #1b1a1d", hem=6.75, sleeve=.95, arm=(3, 3.2, 3), pockets=True, buttons=5, button=None, open_=0.0, collar=False, ease=None, roll=0, label="shirt", vents=True, full=(1.10, 1.16, 1.12), **kw):
    """ao ba ba, the southern farmer's shirt (black, brown); also the northern ao canh (mat="cotton #5b3626"): no collar, buttoned in front, slit at the sides, two pockets low in front. open_: cm the front stands open; roll: rolled-up sleeves (sleeve=.6)"""
    m = S(mat)
    v = [(92, 7.45, 1.5), (-92, 7.45, 1.5)] if vents else []
    g = [("neck", open_), ("rib", open_ * 1.2), (Z(hem) + .5, open_ * 1.5), (Z(hem), .9 + open_ * 1.8)] if open_ else shut(Z(hem) + .6, hem, 1.2)
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=3, ease=ease or dict(chest=3, waist=3.6, hip=3.6), straight=.95, sleeve=sleeve, arm=arm, neck=(7.2, 0) if collar else (7.6, 3), front=g, vents=v, full=full, slack=(1.01, 1.06), **kw)
    o.trim(c, "neck", m, 1.4, inset=0, thick=.2)
    if open_:
        o.trim(c, "front", m, 2.2, inset=.05, thick=.16)
    else:
        front_edge(o, c, m, hem, 10.4)
    o.trim(c, "hem", m, 1.6, inset=.05, thick=.1)
    if collar:
        stand(o, c, 3, mat=m)
    if buttons:
        o.row(c, 1.0 + open_, 10.25, Z(hem) + .75, buttons, S(button) if button else m, .62, lift=.25, kind="flat" if button else "knot")
        if not button:
            for z in np.linspace(10.25, Z(hem) + .75, buttons):
                o.lace(c, o.front(c, np.array([-1.8, -.4, 1.0]) * CM, z), m, .45, .25, lift=.2)
    if pockets:
        for s in (1, -1):
            o.pocket(c, s * 9.5, 7.72, 12.5, 13, 0, swell=.5)
            o.flat(c, s * 3.2, s * 15.8, 7.62, 7.74, m, lift=.2, thick=.14)
    if roll:
        o.trim(c, "cuff", m, roll, inset=-.25, thick=.5, fold=False)
        o.trim(c, "cuff", m, roll * .75, inset=.2, thick=.9, fold=False)
    return c


def linh_tap(o, mat="cotton #243050", trim=RED, hem=7.2, collar=0, sleeve=.93, buttons=7, pockets=False, cuff=None, ease=None, label="jacket", **kw):
    """jacket of the Tonkinese and Annamese riflemen: blue (or white "cotton #e4dfd2", khaki KHAKI after 1900), short and loose, small brass buttons, piped; collar: cm of a standing collar"""
    m = S(mat)
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=2, ease=ease or dict(chest=2.6, waist=3, hip=3.4), straight=.8, sleeve=sleeve, arm=(2.6, 3, 2.6), neck=(7.2, 0), front=shut(Z(hem) + .35, hem, 1.2), vents=[(92, 7.55, 1.2), (-92, 7.55, 1.2)], full=(1.07, 1.12, 1.08), slack=(1.0, 1.06), **kw)
    if collar:
        stand(o, c, collar, mat=m)
    if trim:
        t = S(trim)
        front_edge(o, c, m, hem)
        front_edge(o, c, t, hem, width=.7, y=-.2, thick=.24)
        for e, w in (("neck", 1.3), ("cuff", 1.6), ("hem", .8)):
            o.trim(c, e, t, w, inset=.05, thick=.16)
        for s in (1, -1):                                       # point of braid on the sleeve
            a = np.linspace(20, 160, 13)
            o.lace(c, o.on_arm(c, .84 - .06 * (1 - np.abs(a - 90) / 70), a, s), t, .9, .2, lift=.35)
    else:
        front_edge(o, c, m, hem)
    o.row(c, 1.0, 10.55, Z(hem) + .4, buttons, "brass", .62)
    if cuff:
        o.cuffs(c, 7, S(cuff), out=.2, flare=.15)
    if pockets:
        for s in (1, -1):
            o.pocket(c, s * 8.5, 9.55, 11, 12, 4.5, button="brass", swell=.4)
    return c


def quilted_vest(o, mat="quilt #6d6a42 size=.36", hem=7.15, trim=None, ties=True, ease=None, label="vest", **kw):
    """ao tran thu, the padded vest of the Viet Minh and Dien Bien Phu soldiers, closed at the side"""
    m = S(mat)
    c = top(o, label, m, fabric="quilt", hem=hem, flare=1, ease=ease or dict(chest=2.4, waist=2.4, hip=2.6), straight=.6, sleeve=None, neck=(8, 2), full=(1.03, 1, 1.03), armhole=-1.0, **kw)
    t = S(trim or "cotton " + scol(mat))
    for e in ("neck", "armhole", "hem"):
        o.trim(c, e, t, 1.4, inset=0, thick=.16)
    if ties:
        for z in (9.0, 8.3, 7.6):
            B = o.front(c, np.array([-11, -13, -15.5]) * CM, z)
            o.lace(c, B, t, 1.3, .2, lift=.15)
            o.buttons(c, B[1:2], "horn", .7, lift=.4, kind="flat")
    return c


def rice_roll(o, mat="cotton #6b6a45", side=1, r=3.5, low=-60, z=7.5, pinch=13, label="rice_roll"):
    """ruot tuong: the cloth tube with rice worn over one shoulder, tied into sausages"""
    return roll(o, loop(o, side, low, z), r, mat, pinch, label=label)


def loincloth(o, mat="jarai", front=48, back=36, width=22, band=7, z=7.45, fringe=5, fringe_mat=None, folds=2, label="loincloth", lay=2, back_width=None):
    """kho (Vietnam's farmers and highlanders), maro of cloth: a long strip wound round the hips, drawn through between the legs, both ends hanging down. front, back: length of the hanging ends in cm (0 = tucked away); lay: turns round the waist"""
    m = S(mat)
    zz = Z(z)

    def legs(P):
        y = np.abs(P[:, 1]) / CM
        fw = np.where(P[:, 0] > .2, lin(P[:, 2], [(5.7, 3.8), (6.1, 5.2), (6.7, 9.5), (7.15, 17), (7.4, 26)]), lin(P[:, 2], [(5.7, 3.4), (6.2, 3.8), (6.7, 7), (7.15, 16), (7.4, 26)]))
        return (y - fw) * CM
    c = o.tight(label, m, "trunk", z=(5.86, zz + .1), thick=.3, lift=.12, sag=.12, fabric="cotton", slits=dict(leg=legs))
    o.trim(c, "leg", m, 1.4, inset=-.1, thick=.35, fold=False)
    o.sash(zz, band, m, folds=lay + 1, depth=.42, taut=.55, lift=.1, slant=.5, label=label)
    if front:
        fall(o, 0, zz - .02, front, (width * .8, width), soft_folds(folds, .55), m, lift=.75, label=label, fringe=fringe, fringe_mat=fringe_mat)
    if back:
        fall(o, 180, zz - .02, back, ((back_width or width) * .8, back_width or width), soft_folds(folds, .55), m, lift=.75, label=label, fringe=fringe, fringe_mat=fringe_mat, seed=4)
    return c


def highland_tunic(o, mat="cotton #1c1b22", bands="ede", hem=6.9, sleeve=None, chest="cotton #a3241c", stripe="#a3241c", arm=(3, 3, 2.5), ease=None, buttons=True, fringe=4, label="tunic", band_w=9, **kw):
    """tunic of the Central Highlands (Ede, Bana, Jarai): black pullover with woven bands at the hem, armholes and sleeves; chest: the red breast piece with rows of bronze buttons (None = without); sleeve=None or .95"""
    m, b = S(mat), along(bands, band_w)
    c = top(o, label, m, fabric="cotton", hem=hem, flare=3, ease=ease or dict(chest=3, waist=3.6, hip=3.6), straight=.95, sleeve=sleeve, arm=arm, neck=(7.0, 9), vents=[(92, "hip", 1), (-92, "hip", 1)], full=(1.07, 1.1, 1.08), armhole=1.5, **kw)
    s = S("cotton " + scol(stripe))
    o.trim(c, "hem", b, band_w, inset=.8, thick=.1)
    o.trim(c, "neck", s, 1.0, inset=0, thick=.2)
    o.trim(c, "armhole" if sleeve is None else "cuff", s if sleeve is None else along(bands, 6), 1.6 if sleeve is None else 6, inset=0 if sleeve is None else .5, thick=.14)
    for y in (12.0, -12.0):                                      # stripes from the shoulder down
        z = np.linspace(10.25, Z(hem) + band_w * CM + .1, 20)
        for dy, w in ((0, 1.0), (1.7, .35), (-1.7, .35)):
            for bk in (False, True):
                o.lace(c, o.front(c, (y + dy) * CM + 0 * z, z, bk), s, w, .08, lift=.03, label=label + "_trim")
    if chest:
        z1 = 10.75 - 9 * CM
        o.flat(c, -8, 8, z1 - 8.5 * CM, z1 + .02, S(chest), lift=.08, thick=.14)
        if buttons:
            for i in range(4):
                o.lace(c, o.front(c, np.array([-7, 0, 7]) * CM, z1 - (1.4 + 2 * i) * CM), "cotton #d9b04a", .4, .12, lift=.2, label=label + "_trim")
                o.buttons(c, o.front(c, np.linspace(-6, 6, 5) * CM, z1 - (1.4 + 2 * i) * CM), "bronze", .55, lift=.3)
    if fringe:
        edge_fringe(o, c, "hem", fringe, S("cotton " + scol(stripe)), gap=1.1, r=.13)
    return c


def back_basket(o, height=48, r=(11, 16), mat="basket kind=twill #a8844e", strap="basket kind=braid #8a6a3a", z=7.7, lid=False, load=None, label="basket"):
    """gui: the carrying basket of the highlanders on two plaited straps. r = radius below and above in cm; load: a material heaped in it"""
    m, H, f = S(mat), height, 24
    try:
        S(strap)
    except ValueError:
        strap = "rope"
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    sq = lambda k: (np.abs(np.cos(a)) ** k + np.abs(np.sin(a)) ** k) ** (-1 / k)
    rows = []
    for t in np.linspace(0, 1, 13):
        q = r[0] + (r[1] - r[0]) * t ** .8 + 1.2 * np.sin(np.pi * t)
        s = sq(5 - 2.8 * t)                                     # square below, round at the rim
        rows.append(np.stack([q * s * np.cos(a) * .86, q * s * np.sin(a), 0 * a + H * t], 1))
    V = np.array(rows)
    p = grid(V, wrap=True, mat=m)
    p = p + grid(V[:, :] * (.96, .96, 1), wrap=True, mat=m).flip() + grid(np.stack([V[0] * (.01, .01, 1), V[0]]), wrap=True, mat=m).flip()
    for i, w in ((0, .9), (4, .45), (8, .45), (12, 1.0)):
        p = p + tube(V[i] * (1.015, 1.015, 1), w * .8, 8, S("bamboo #8a6a3a"), closed=True, caps=False)
    for q in (45, 135, 225, 315):                               # corner canes and feet
        j = int(q / 9)
        p = p + tube(np.concatenate([[V[0][j] * (1.02, 1.02, 1) - (0, 0, 3.5)], V[:, j] * (1.03, 1.03, 1)]), .75, 7, S("bamboo #9a7a44"))
    if load:
        p = p + ball(1, S(load), 20).scale((r[1] * .82, r[1] * .92, 6)).move(0, 0, H - 2)
    if lid:
        p = p + lathe([(r[1] * 1.05, H - 1), (r[1] * 1.06, H + 2), (r[1] * .6, H + 7), (0, H + 8.5)], 32, m).scale((.87, 1, 1))
    p = p.move(r[1] * .86 + .8, 0, -H * .42)
    p, M = o.put(p.scale(CM), 180, z, label=label, lift=.2)
    for s in (1, -1):
        P = [(-1.45, .55 * s, 9.9), (-.9, .78 * s, 10.72), (-.05, .92 * s, 10.95), (.75, .98 * s, 10.3), (.95, 1.12 * s, 9.6), (.55, 1.38 * s, 8.95), (-.2, 1.42 * s, 8.55), (-1.1, 1.05 * s, 8.2), (-1.5, .7 * s, 8.0)]
        o.lay(P, 2.8, S(strap), .5, label=label)
    return p


# ================================================================ Java
def kain(o, mat="parang #2b1d18 #dfcda2 #8a5a30 size=.75", hem="calf", waist=8.05, pleats=8, at=-6, width=(8, 12), edge="cotton #e6dcc0", flare=2.0, ease=1.2, full=(1.02, 1.08), lift_front=0.0, label="kain", tail=None, **kw):
    """batik cloth wrapped round the hips, its end laid in narrow pleats (wiru) in front. hem: calf (court), knee or 4.6 (soldiers, over knee trousers); lift_front: cm the front edge is hitched up; pleats=0: plain sarong; edge: the white border (None: Solo fashion)"""
    m = S(mat)
    zh = Z(hem)
    cut = dict(low=hemline(o, {0: zh + lift_front * CM, 35: zh + lift_front * .6 * CM, 90: zh + .02, 180: zh})) if lift_front else None
    c = o.skirt(label, m, fabric=F(mat), waist=waist, hem=hem, ease=ease, flare=flare, full=full, cuts=cut, **kw)
    soften(o, c)
    o.trim(c, "low" if cut else "hem", S(edge) if edge else m, .9, inset=.1, thick=.08)
    if pleats:
        l = (Z(waist) - zh) / CM - lift_front
        fall(o, at, Z(waist) - .02, l + 1.5, width, knife(pleats, .55), m, edge=edge, lift=.45, label=label, drop=(1.5, -1.0), wave=.35, thick=.12)
    else:                                                       # the seam fold of a sarong
        fall(o, at, Z(waist) - .02, (Z(waist) - zh) / CM - .5, (13, 17), [(0, 0), (.06, .5), (.5, .65), (.94, .5), (1, .05)], m, lift=.3, label=label, wave=.3, drop=(.5, -.5))
    return c


def sabuk(o, mat="cindhe", z=(7.65, 8.75), turns=5, epek="velvet #1a1a20", buckle="gold", border="gold", end=0, seed=0, label="sabuk"):
    """the long cloth wound tightly round waist and belly (sabuk, lonthong, stagen) and over it the belt (epek) with its ornate buckle (timang). z = (low, high); epek=None: without; end: cm of a loose end at the left hip"""
    z0, z1 = Z(z[0]), Z(z[1])
    m = S(mat)
    s = o.sash((z0 + z1) / 2, (z1 - z0) / CM, m, folds=turns, depth=.28, taut=.93, lift=.12, slant=.35, seed=seed, label=label)
    if end:
        fall(o, 62, z0 + .3, end, (9, 12), soft_folds(3, .6), m, lift=.5, label=label, fringe=4)
    if epek:
        h = z0 + (z1 - z0) * .42
        o.belt(h, 4.6, S(epek), label="epek", thick=.3)
        if border:
            for d in (-1.9, 1.9):
                o.belt(h + d * CM, .45, S(border), label="epek", thick=.42)
        o.put(timang(buckle), 0, h, label="epek", lift=.3)
    return s


def timang(metal="gold", stone="#7a1420"):
    """Javanese belt buckle: a pierced oval plate with a stone, and the small slide beside it"""
    m = S(metal)
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    q = 1 + .07 * np.cos(8 * a)
    p = grid(np.array([np.stack([0 * a + x, 4.1 * r_ * q * np.cos(a), 2.9 * r_ * q * np.sin(a)], 1) for x, r_ in ((0, 1), (.5, 1), (.8, .92), (.55, .74), (.75, .6), (1.1, .5), (1.2, .02))]), wrap=True, mat=m)
    p = p if (p.normals()[:, 0]).sum() > 0 else p.flip()
    p = p + ball(1, "glass " + stone, 14).scale((.75, 1.5, 1.05)).move(1.15, 0, 0)
    for i in range(12):
        t = i * np.pi / 6
        p = p + ball(.28, m, 8).move(.8, 3.3 * np.cos(t), 2.3 * np.sin(t))
    return (p + box(.7, 1.5, 5.2, m).bevel(.2, 2).move(.35, 6.4, 0)).scale(CM)


def short_back(o, hem, arch=8.3, half=9.0, front=None):
    """a cut for jackets: lower edge high and arched behind to make room for the kris (krowok), long and pointed in front"""
    zh = Z(hem)
    zf = Z(front) if front is not None else zh

    def fn(P):
        a = np.abs(o.angle(P))
        base = np.interp(a, [0, 14, 60, 110], [zf, zf + .10, zh, zh])
        y = np.abs(P[:, 1]) / CM
        up = np.where(a > 100, (Z(arch) - zh) * np.clip(1 - (y / half) ** 4, 0, 1), 0)
        return np.where(o.is_arm(P), -1, base + up - P[:, 2])
    return fn


def sikepan(o, mat="broadcloth #17181e", trim="gold", hem=7.75, collar=4.0, open_=(2.5, 5.5), buttons=7, button="gold", kris=True, sleeve=.96, arm=(1.8, 1.8, 1.0), cuffs=6, braid=0, ease=None, front=None, label="jacket", trim_w=1.4, **kw):
    """Javanese court and regimental jacket: waist-long, standing collar, open in front over shirt or bare chest, cut out behind for the kris. trim: gold or silver lace on all edges (None: plain); braid: rows of braid across the chest; open_ = half gap at chest and hem, 0 = closed with buttons"""
    m = S(mat)
    a, b = (open_, open_) if np.isscalar(open_) else open_
    fr = [("neck", max(a * .4, .05)), ("chest", max(a, .05)), (Z(hem), max(b, .05))] if b else shut(Z(hem) + .1, hem, .6)
    c = top(o, label, m, fabric=F(mat, "wool"), hem=min(Z(hem), Z(front) if front else 99), flare=1, ease=ease or dict(chest=1.6, waist=1.4, hip=2), straight=.25, sleeve=sleeve, arm=arm, neck=(6.9, 0), front=fr,
              full=(1.04, 1.07, 1.03), slack=(1.0, 1.05), cuts=dict(tail=short_back(o, hem, arch=Z(hem) + (.55 if kris else 0), front=front)), **kw)
    if collar:
        stand(o, c, collar, mat=m, thick=.4)
        if trim:
            stand(o, c, collar * .28, mat=S(trim), thick=.52, label=label + "_trim")
    t = S(trim) if trim else m
    if not b:
        front_edge(o, c, t, hem, 10.6, 1.0, -.3, .2)
    for e in ("front", "tail", "cuff"):
        o.trim(c, e, t, trim_w if trim else .8, inset=.1, thick=.16)
    if trim and cuffs:
        for s in (1, -1):
            q = np.linspace(-175, 175, 40)
            for k, w in ((cuffs, .7), (cuffs - 1.6, .35)):
                o.lace(c, o.on_arm(c, sleeve - .012 - (k + 2.2 * np.clip(1 - np.abs(q - 90) / 60, 0, 1)) * CM / 4.5, q, s), t, w, .15)
    if buttons:
        for s in (1, -1) if a > .3 else (1,):
            o.row(c, (s * (a * .5 + 2.4), s * (b + 2.4)), 10.4, Z(hem) + .22, buttons, S(button), .6)
    for i in range(braid):
        z = 10.2 - i * (10.2 - Z(hem) - .3) / max(braid - 1, 1)
        for s in (1, -1):
            o.lace(c, o.front(c, np.linspace(a * .8 + 1.0, 11.5, 8) * CM * s, z), t, .8, .16)
            o.buttons(c, o.front(c, [s * 11.8 * CM], [z]), S(button), .6, lift=.1)
    return c


def surjan(o, mat="lurik rows=surjan", hem=7.35, front=6.95, collar=4.2, button="brass", kris=True, sleeve=.95, arm=(2.4, 2.4, 1.6), ease=None, label="jacket", cuffs=None, **kw):
    """surjan of Yogyakarta and Solo: striped lurik jacket, high collar with three pairs of buttons, a pointed front, short behind for the kris; regiments: lurik rows=patangpuluh, jagakarya, mantrijeron, ketanggung"""
    m = S(mat)
    c = top(o, label, m, fabric="cotton", hem=front, flare=1.5, ease=ease or dict(chest=2.4, waist=2.2, hip=2.8), straight=.45, sleeve=sleeve, arm=arm, neck=(6.8, 0), front=shut(8.0, front, 2.4), full=(1.06, 1.12, 1.04), slack=(1.0, 1.06),
              cuts=dict(tail=short_back(o, hem, arch=Z(hem) + (.6 if kris else 0), front=front)), **kw)
    stand(o, c, collar, mat=m, thick=.38)
    front_edge(o, c, m, 8.0)
    for e in ("front", "tail", "cuff"):
        o.trim(c, e, m, 1.3, inset=.05, thick=.14)
    o.row(c, 1.0, 10.62, 8.15, 6, S(button), .6)
    o.buttons(c, o.front(c, np.array([6.5, -6.5]) * CM, np.array([9.75, 9.75])), S(button), .7)
    if cuffs:
        o.cuffs(c, 5, S(cuffs), out=.1, flare=.05)
    return c


def beskap(o, mat="broadcloth #1b1c22", hem=7.6, front=7.05, collar=4.5, trim=None, button="gold", kris=True, sleeve=.96, arm=(1.9, 1.9, 1.3), label="jacket", ease=None, flowers=None, **kw):
    """beskap: tight jacket closed aslant over the chest with two rows of buttons, cut out behind for the kris, pointed in front. flowers: material of embroidered front edges and cuffs"""
    m = S(mat)
    c = top(o, label, m, fabric=F(mat, "wool"), hem=front, flare=1, ease=ease or dict(chest=1.7, waist=1.4, hip=2), straight=.25, sleeve=sleeve, arm=arm, neck=(6.8, 0), full=(1.03, 1.07, 1.02), slack=(1.0, 1.05), cuts=dict(tail=short_back(o, hem, arch=Z(hem) + (.6 if kris else 0), front=front)), **kw)
    stand(o, c, collar, mat=m, thick=.42)
    z = np.linspace(10.6, front + .1, 26)
    y = -np.interp(z, [front, 8.0, 9.6, 10.6], [1.5, 6.0, 8.0, 1.0])
    o.lace(c, o.front(c, y * CM, z), S(flowers or trim or mat), 3.2 if flowers else 1.2, .22, lift=.05, label=label + "_edge")
    for s, k in ((-1, 0), (1, 0)):
        o.row(c, (s * 9.0, s * 6.0), 9.7, 8.05, 5, S(button), .65)
    for e in ("tail", "cuff"):
        o.trim(c, e, S(trim) if trim else m, 1.2, inset=.1, thick=.15)
    if flowers:
        o.cuffs(c, 7, S(flowers), out=.1, flare=.05)
    return c


def jubah(o, mat="cotton #e2dccd", hem=2.6, sleeve=1.0, arm=(4, 6, 10), v=22, open_=0.0, collar=2.5, ease=None, flare=9, belt=True, buttons=9, full=(1.14, 1.2, 1.3), label="jubah", trim=None, **kw):
    """the long white robe of Diponegoro's holy warriors (also hem="knee"): wide sleeves, buttoned slit on the chest, held by a sash. open_ > 0: a coat worn open over other clothes, half gap in cm"""
    m = S(mat)
    fr = [("neck", open_ * .5 + .05), ("waist", open_), (Z(hem), open_ * 2.2)] if open_ else [("neck", .05), (10.75 - v * CM, .05), (10.70 - v * CM, -.5), (Z(hem), -1)]
    c = top(o, label, m, fabric=F(mat), hem=hem, flare=flare, ease=ease or dict(chest=3.5, waist=4, hip=5), straight=.9, sleeve=sleeve, arm=arm, neck=(6.8, 0), front=fr, vents=[(92, 5.2, 2), (-92, 5.2, 2)] if Z(hem) < 5 else [], full=full, slack=(1.02, 1.05), cinch=("waist",) if belt else (), **kw)
    if collar:
        stand(o, c, collar, mat=m)
    o.trim(c, "front", S(trim) if trim else m, 2.0 if not trim else 2.6, inset=.05, thick=.15)
    if not open_:
        o.row(c, 1.0, 10.6, 10.75 - v * CM + .1, buttons, m, .5, kind="knot")
        for s in (1, -1):                                       # tucks beside the slit
            for y in (4, 5.4, 6.8):
                z = np.linspace(10.4, 10.75 - v * CM, 14)
                o.lace(c, o.front(c, 0 * z + s * y * CM, z), m, .45, .12, lift=.02)
    for e in ("hem", "cuff"):
        o.trim(c, e, m if not trim else S(trim), 1.4, inset=.05, thick=.1)
    if trim:
        o.trim(c, "neck", S(trim), 1.6, inset=.05, thick=.15)
    return c


def sampir(o, mat="cotton #cfc6b0", side=1, width=13, low=-62, z=7.6, end=0, folds=5, depth=1.0, label="sampir", seed=0):
    """a folded cloth worn as a loop from one shoulder (1 = left) to the other hip: the sarong of the night guard, Diponegoro's shawl. end: cm hanging down behind the shoulder"""
    p = band(o, loop(o, side, low, z), width, mat, folds, depth, True, label=label, seed=seed, lift=.25)
    if end:
        fall(o, 180 - 28 * side, 10.4, end, (8, 13), soft_folds(3, .7), S(mat), lift=1.0, label=label, fringe=3, soft=False)
    return p


def dodot(o, mat="semen #ddcfa8 #3a241a #8f5f34 size=1.3", hem="shin", left=True, train=True, waist=8.05, edge="gold", flare=7, label="dodot", **kw):
    """the great ceremonial cloth of Javanese nobles (dodot, kampuh): twice as wide as a kain, gathered in bunches of folds at the hips, one corner falling low"""
    m = S(mat)
    zh, s = Z(hem), 1 if left else -1
    c = o.skirt(label, m, fabric=F(mat), waist=waist, hem=zh - .5, ease=2.2, flare=flare, full=(1.10, 1.35), cuts=dict(low=hemline(o, {-180: zh + .5, -90: zh + .9, -30: zh + 1.2, 0: zh + .9, 60: zh + .1, 90: zh - .4, 140: zh, 180: zh + .5} if left else {-180: zh + .5, -140: zh, -90: zh - .4, -60: zh + .1, 0: zh + .9, 30: zh + 1.2, 90: zh + .9, 180: zh + .5})), **kw)
    soften(o, c)
    if edge:
        o.trim(c, "low", S(edge), 1.1, inset=.2, thick=.12)
    P, _ = o.spot(np.linspace(-150, 100, 16) * s, np.interp(np.linspace(0, 1, 16), [0, .5, 1], [7.5, 7.15, 7.55]))
    band(o, P, 12, mat, 5, 1.5, label=label, lift=.4, taper=[(0, .5), (.3, 1), (.8, 1.1), (1, .5)])      # the rolled-over upper edge
    fall(o, 78 * s, 7.75, 58, (11, 24), soft_folds(5, 1.5), m, edge=edge, lift=1.6, label=label, drop=(-6, 10), wave=1.2)
    fall(o, 20 * s, 7.7, 46, (9, 15), knife(6, .7), m, edge=edge, lift=1.0, label=label, drop=(2, -3), wave=.5)
    return c


BREGADA = dict(                                                 # Yogyakarta's palace regiments: jacket, trousers, vest, sash, kain, stockings
    wirabraja=dict(jacket="broadcloth #971c1a", trousers="broadcloth #971c1a", shirt="cotton #e8e3d6", sash="cotton #2c4a86", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose="cotton #e8e3d6", trim="gold"),
    dhaeng=dict(jacket="cotton #e8e3d6", trousers="cotton #e8e3d6", shirt=None, sash="cindhe", kain="kawung #e4ddc8 #2a2420 #7a4a26 size=.8", hose="cotton #e8e3d6", trim="broadcloth #971c1a", stripe="broadcloth #971c1a", braid=4, long=True, open_=0),
    patangpuluh=dict(jacket="lurik rows=patangpuluh", trousers="broadcloth #971c1a", shirt="cotton #a81e1c", sash="cotton #2c4a86", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose="cotton #e8e3d6"),
    jagakarya=dict(jacket="lurik rows=jagakarya", trousers="lurik rows=jagakarya", shirt="cotton #c8702a", sash="cindhe", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose="cotton #17181c"),
    prawirotama=dict(jacket="broadcloth #17181d", trousers="cotton #e8e3d6", shirt="cotton #a81e1c", sash="cindhe", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose="cotton #17181c", trim="gold"),
    nyutra=dict(jacket="broadcloth #971c1a", trousers="broadcloth #971c1a", shirt="cotton #e0a62a", sash="cotton #2c4a86", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose=None, trim="gold", sleeveless=True),
    nyutra_hitam=dict(jacket="broadcloth #17181d", trousers="broadcloth #17181d", shirt="cotton #e0a62a", sash="cotton #2c4a86", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose=None, trim="gold", sleeveless=True),
    ketanggung=dict(jacket="lurik rows=ketanggung", trousers="lurik rows=ketanggung", shirt="cotton #e8e3d6", sash="cindhe", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose="cotton #e8e3d6"),
    mantrijeron=dict(jacket="lurik rows=mantrijeron", trousers="lurik rows=mantrijeron", shirt="cotton #e8e3d6", sash="cindhe", kain="kawung #e4ddc8 #28386a #28386a size=.8", hose="cotton #e8e3d6"),
    surakarsa=dict(jacket="cotton #e8e3d6", trousers="cotton #e8e3d6", shirt="cotton #e8e3d6", sash="cotton #7a5a3a", kain="parang #2b1d18 #dfcda2 #8a5a30 size=.7", hose=None),
    bugis=dict(jacket="broadcloth #17181d", trousers="broadcloth #17181d", shirt=None, sash="cindhe", kain=None, hose=None, trim="gold", long=True, open_=0))


def undershirt(o, mat="cotton #e8e3d6", buttons=7, label="vest"):
    """what shows of a shirt under an open jacket (no simulation)"""
    ready(o)
    c = o.tight(label, S(mat), "trunk", z=(7.4, 10.74), thick=.3, lift=.15, sag=.12)
    o.trim(c, "neck", S(mat), 1.6, inset=0, thick=.25)
    front_edge(o, c, S(mat), 8.0, 10.6, 2.6, 0, .12)
    o.row(c, 0, 10.45, 8.4, buttons, "bone", .42, kind="flat")
    return c


def bregada(o, name="wirabraja", rifle=True, **over):
    """a soldier of the Yogyakarta palace regiments from the skin to the jacket (names: BREGADA; keys can be overridden: jacket trousers shirt sash kain hose trim). Hats: headgear.py; shoes: limbs.shoe("buckle shoe") for those with stockings, else bare feet"""
    k = {**dict(trim=None, stripe=None, braid=0, long=False, open_=(2.6, 5.5), sleeveless=False, kain_hem=4.75), **BREGADA[name], **over}
    if k["hose"]:
        o.tight("hose", S(k["hose"]), t=(.5, 1.25), sag=.10)
    trousers(o, k["trousers"], "straight" if k["long"] else "knee", trim=k["trim"] if not k["long"] else None, trim_w=1.0, stripe=k["stripe"])
    if k["shirt"] and k["sleeveless"]:                           # a sleeveless coat over a shirt with coloured sleeves
        shirt(o, k["shirt"], hem=7.5, collar=(3, 0), placket=False)
    elif k["shirt"]:
        undershirt(o, k["shirt"])
    if k["kain"]:
        kain(o, k["kain"], hem=k["kain_hem"], pleats=6, at=0, width=(9, 15), lift_front=5, flare=4)
    if k["open_"] and not k["sleeveless"]:
        sabuk(o, k["sash"], z=(7.55, 8.5), turns=3, end=30)
    if k["sleeveless"]:
        c = top(o, "jacket", S(k["jacket"]), fabric="wool", hem=7.45, ease=dict(chest=2.6, waist=2, hip=2.6), straight=.4, sleeve=None, neck=(7.4, 0), front=[("neck", .06), (7.45, .06)], full=(1.04, 1, 1.04), armhole=1.5)
        for e in ("neck", "front", "armhole", "hem"):
            o.trim(c, e, S(k["trim"] or k["jacket"]), 1.6, inset=.05, thick=.16)
        o.row(c, 1.6, 10.3, 7.9, 6, "gold", .7)
    elif "lurik" in k["jacket"]:
        c = sikepan(o, k["jacket"], trim=k["trim"], open_=k["open_"], button="brass", hem=8.0 if k["open_"] else 7.7)
    else:
        c = sikepan(o, k["jacket"], trim=k["trim"], open_=k["open_"], braid=k["braid"], hem=8.0 if k["open_"] else 7.7)
    if not k["open_"] or k["sleeveless"]:
        sabuk(o, k["sash"], z=(7.55, 8.35), turns=3, end=30)
    return c


# ================================================================ Aotearoa
def waistband(o, mat="taniko", z=8.0, width=6, thick=.4, cord=FLAX, tie=True, label="belt"):
    """woven belt (tatua, taniko band) with plaited cords at its edges and hanging ties"""
    p = o.belt(z, width, along(mat, width), label=label, thick=thick)
    if cord:
        for d in (1, -1):
            o.belt(Z(z) + d * (width / 2 - .2) * CM, .55, S("rope " + cord), label=label, thick=thick + .25)
    if tie:
        for i, s in enumerate((1, -1)):
            o.cord([(1.05, s * .12 - .5, Z(z) - .05), (1.15, s * .16 - .52, Z(z) - .45), (1.1, s * .2 - .5 + .03 * i, Z(z) - .95 - .12 * i)], .28, S("rope " + (cord or FLAX)), label=label)
    return p


PIU = dict(bands=([(.17, .034), (.25, .012), (.47, .034), (.55, .012), (.77, .034), (.85, .012)], 0, 1), chevron=([(.22, .040), (.32, .013), (.52, .040), (.62, .013), (.82, .040), (.92, .013)], .075, 14),
           teeth=([(.30, .055), (.62, .055), (.93, .05)], .09, 24), plain=([(.96, .02)], .02, 30))


def piupiu(o, length=42, z=7.9, n=230, colors=("#cdb67c", "#1d1813"), pattern="chevron", belt="taniko", belt_w=5.5, width=.62, angles=(-180, 180), layers=2, seed=0, vary=.03, label="piupiu"):
    """the swinging waist garment of rolled flax strands, natural and black-dyed in bands. pattern: chevron bands teeth plain (PIU: places and half widths of the black bands, height and number of the zigzags); angles: (-60, 60) makes an apron (maro) of it; belt: material of the woven band (None = without)"""
    r = RNG(seed)
    zz = Z(z)
    black, amp, waves = PIU[pattern]
    f = [S("straw %s scale=2 var=.2" % c) if c[0] == "#" else S(c) for c in colors]
    for k in range(layers):
        m = int(n * (angles[1] - angles[0]) / 360 * (1 if k == layers - 1 else .75))
        full = angles[1] - angles[0] > 355
        a = np.linspace(angles[0], angles[1], m, endpoint=not full) + r.uniform(-.4, .4, m)
        P, N = o.spot(a, zz + 0 * a)
        N = unit(N * (1, 1, 0))
        P = P + N * (.25 + .55 * k) * CM
        up = amp * (np.abs((a / 360 * waves) % 1 - .5) * 2 - .5) + r.uniform(-.006, .006, m)
        edges = np.clip([[q + sg * h + up for sg in (-1, 1)] for q, h in black], .03, .985).reshape(-1, m).T
        cut = np.concatenate([np.zeros((m, 1)), np.sort(edges, 1), np.ones((m, 1))], 1)
        bunch(o, P, N, length * (1 if k == layers - 1 else .97), f, "strand", width, cuts=cut, seg=lambda s, i: i % 2, lift=(.25 + .55 * k, 1.0 + .9 * k), vary=vary, stray=.03, stiff=.82, seed=seed + k, soft=True, sides=5, out=.12, label=label)
    if belt:
        waistband(o, belt, zz + .1, belt_w, .5, colors[0] if colors[0][0] == "#" else FLAX, label=label)


def maro(o, length=36, front=62, back=0, z=7.75, colors=("#b99d62", "#2a2018"), belt="taniko", belt_w=6, seed=0, tags=True, label="maro", **kw):
    """fighting apron of flax: strands in front (front = half angle) and behind (back), on a woven belt"""
    o.tight(label, S("whatu"), "trunk", z=(5.86, zz_(z)), thick=.25, lift=.1, fabric="cotton", slits=dict(leg=lambda P: (np.abs(P[:, 1]) / CM - lin(P[:, 2], [(5.7, 4), (6.2, 5.5), (6.8, 12), (7.3, 26)])) * CM))
    for a, h in ((0, front), (180, back)):
        if h:
            piupiu(o, length, z, colors=colors, belt=None, angles=(a - h, a + h), layers=2, seed=seed + a, vary=.10, label=label, **{**dict(pattern="bands"), **kw})
    if belt:
        waistband(o, belt, zz_(z) + .1, belt_w, .5, label=label)


def zz_(z):
    return Z(z)


def rapaki(o, mat="whatu", hem="knee", z=8.0, tags=True, border="niho", belt="taniko", tag=("#a98f58", "#2a2119"), flare=3, seed=0, label="rapaki", row=5.0, gap=1.5, length=11, **kw):
    """waist mat or short kilt of twined flax from waist to knee, covered with flax tags (tags) or plain with a patterned border"""
    m = S(mat)
    c = o.skirt(label, m, fabric="wool", waist=z, hem=hem, ease=1.4, flare=flare, full=(1.02, 1.08), **kw)
    soften(o, c)
    if border and not tags:
        o.trim(c, "hem", along(border, 7), 7, inset=.3, thick=.14)
        edge_fringe(o, c, "hem", 4, S("straw " + tag[0]), gap=.7, r=.14)
    if tags:
        flax_tags(o, c, tag, row=row, gap=gap, length=length, edge="waist", seed=seed, label=label, soft=True, dark=.18, width=.8)
    if belt:
        waistband(o, belt, Z(z) + .02, 5.5, .5, label=label)
    return c


def flax_tags(o, c, colors=("#b39a62", "#8f7746", "#2a2119"), row=4.5, gap=1.7, length=14, width=1.0, edge="neck", dark=.12, seed=0, keep=None, lift=(.2, 1.4), stray=.16, label="tags", soft=False, shape="tag", start=1.0, rows=4, vary=.28, flip=.35, pick=None):
    """covers cloth c with hanging flax tags in rows (pake, rapaki, rain capes); colors: natural shades, the last one dyed: share `dark` of them"""
    P, N, B, rn = roots(c, row, gap, start, edge=edge, seed=seed, keep=keep)
    r = RNG(seed + 1)
    k = len(colors)
    p = r.integers(0, max(k - 1, 1), len(P))
    p = np.where(r.uniform(0, 1, len(P)) < dark, k - 1, p) if pick is None else pick(B, rn, r)
    f = [S("straw %s scale=2 rough=.7" % q) if q[0] == "#" else S(q) for q in colors]
    return bunch(o, P, N, length, f, shape, width, rows=rows, lift=lift, vary=vary, stray=stray, seed=seed, c=c, pick=p, label=label, soft=soft, flip=flip)


CLOAKS = dict(                                                  # base cloth, what covers it, border
    pake=dict(mat="whatu #a48a55", cover="tags", hem=5.6), korowai=dict(mat="whatu #d6c69c", cover="cords", border="taniko", hem="calf"), kaitaka=dict(mat="whatu #d2bb84", cover=None, border="taniko", hem="calf", border_w=14),
    kiwi=dict(mat="whatu #7a5f3c", cover="feathers", hem="knee", colors=("#5a4129", "#6d5136", "#47331f", "#7d6246"), border="taniko"), pigeon=dict(mat="whatu #b59f6e", cover="feathers", hem="knee", colors=("#2f5f58", "#e6e2d6", "#3a4a6a", "#a8542a"), pattern="blocks", border="taniko"),
    dogskin=dict(mat="hide #b9a57e", cover="fur", hem=4.4, colors=("#ded3b8", "#3a2a1c", "#8a6238")), blanket=dict(mat="wool #7a2420", cover=None, hem="knee", stripes="#1f1d22"), shawl=dict(mat="plaid", cover=None, hem="hip", fringe=6))


def cloak(o, kind="korowai", over="both", mat=None, hem=None, colors=None, border=None, seed=0, label="cloak", dense=1.0, tie=True, side=104, front=30, flare=10, **over_):
    """Maori cloaks, kind: pake (rain cape of flax tags) korowai (black tassels) kaitaka (plain, broad taniko border) kiwi, pigeon (feathers) dogskin blanket shawl (see CLOAKS).
    over: both shoulders (hangs behind the arms), left or right shoulder (the other arm free). dense: more or fewer tags"""
    k = {**dict(border_w=7, pattern=None, stripes=None, fringe=0), **CLOAKS[kind], **{a: b for a, b in dict(mat=mat, hem=hem, colors=colors, border=border).items() if b is not None}, **over_}
    ready(o)
    m, fab = S(k["mat"]), "hide" if kind == "dogskin" else "wool"
    sim = {a: b for a, b in k.items() if a in ("full", "slack", "ease", "frames")}
    if over == "both":
        c = o.cape(label, m, hem=k["hem"], side=side, front=front, flare=flare, thick=.3, **sim)
        top, edges = "neck", ("front", "hem")
    else:
        c = o.mantle(label, m, shoulder=1 if over == "left" else -1, hem=k["hem"], flare=flare * .6, roll=False, fabric=fab, **sim)
        top, edges = "neck" if "neck" in c.cuts else "open", ("open", "hem")
    if k.get("border"):
        o.trim(c, "hem", along(k["border"], k["border_w"]), k["border_w"], inset=.4, thick=.14)
        for e in edges[:1]:
            o.trim(c, e, along(k["border"], k["border_w"] * .6), k["border_w"] * .6, inset=.3, thick=.14)
    if k["stripes"]:
        for i, w in ((4, 4.5), (10.5, 1.2)):
            o.trim(c, "hem", S("wool " + k["stripes"]), w, inset=i, thick=.04, lift=.02, fold=False)
    cover, f = k["cover"], k.get("colors")
    d = from_edge(c, top, ("open",) if "open" in c.cuts else ())
    r = RNG(seed)
    if cover == "tags":
        f = f or ("#ad935a", "#927a48", "#c2aa70", "#33281c")
        flax_tags(o, c, f, row=4.2 / dense, gap=1.55 / dense, length=17, width=1.05, edge=top, seed=seed, dark=.10, lift=(.3, 2.2), stray=.2, label=label, start=2)
    elif cover == "cords":
        P, N, B, rn = roots(c, 9.0, 4.2 / dense, 4, edge=top, seed=seed, jitter=.12, dist=d)
        bunch(o, P, N, 13, S("wool #191512"), "cord", .42, rows=6, lift=(.25, .8), vary=.12, stray=.07, c=c, label=label, seed=seed)
        P, N, B, rn = roots(c, 9.0, 1.1, 4, edge=top, seed=seed, jitter=.1, dist=d)
        bunch(o, P, N, 1.6, S("wool #191512"), "hair", .5, rows=2, lift=(.15, .3), vary=.3, stray=.2, c=c, label=label, seed=seed)
    elif cover == "feathers":
        P, N, B, rn = roots(c, 3.4 / dense, 2.0 / dense, 1.5, edge=top, seed=seed, dist=d)
        a = np.arctan2(B[:, 1], B[:, 0] - .1)
        if k["pattern"] == "blocks":
            q = (np.floor(a / np.pi * 7) + np.floor(rn / 3)) % 2
            p = np.where(q > 0, np.where(rn % 9 > 5, 3, 0), np.where(r.uniform(0, 1, len(P)) < .85, 1, 2))
        elif k["pattern"] == "bands":                           # broad upright bands, a bright row along the hem
            p = np.where(np.floor(a / np.pi * 6 + .5) % 2 > 0, 1, np.where(r.uniform(0, 1, len(P)) < .85, 0, 2))
            p = np.where(B[:, 2] < Z(k["hem"]) + .42, 3, p)
        else:
            p = r.integers(0, len(f), len(P))
        bunch(o, P, N, 6.8 if k["pattern"] else 8.5, ["feather " + q for q in f], "feather", 3.0 if k["pattern"] else 1.9, rows=4, lift=(.15, 1.0), vary=.15, stray=.10 if k["pattern"] else .22, c=c, pick=p, label=label, seed=seed)
    elif cover == "fur":
        P, N, B, rn = roots(c, 2.3 / dense, .95 / dense, 1.0, edge=top, seed=seed, dist=d)
        a = np.arctan2(B[:, 1], B[:, 0] - .1)
        s = np.floor((a / np.pi + 1) * 9 + .12 * wob(B[:, 2] * 3, seed)).astype(int)
        p = np.array([0, 1, 0, 2, 0, 1, 0, 0, 1, 0, 2, 0, 1, 0, 0, 2, 0, 1, 0])[s % 19]
        p = np.where(r.uniform(0, 1, len(P)) < .06, 1 - np.minimum(p, 1), p)
        bunch(o, P, N, 6.0, ["straw %s scale=5 rough=.6" % q for q in f], "hair", .85, rows=4, lift=(.25, 1.4), vary=.3, stray=.22, c=c, pick=p % len(f), label=label, seed=seed, flip=.4)
    if k["fringe"]:
        edge_fringe(o, c, "hem", k["fringe"], S("wool " + (f[0] if f else "#5a2a24")), gap=.8, r=.14)
    if tie and over == "both":
        o.cord([(.72, .55, 10.62), (.95, .2, 10.42), (.98, -.15, 10.38), (.74, -.55, 10.62)], .35, S("rope " + FLAX), label=label)
        for s in (1, -1):
            o.cord([(.98, .02, 10.38), (1.08, .1 * s, 10.05), (1.1, .16 * s, 9.6 - .1 * s)], .25, S("rope " + FLAX), label=label)
    return c


def shawl_kilt(o, mat="plaid", hem="knee", z=8.15, at=-28, fringe=5, flare=4, belt="leather #3a2416", label="kilt", **kw):
    """a shawl or blanket wrapped round the waist as a kilt, as Maori fighters of the 1860s wore it: overlapping in front, fringed, held by a belt"""
    m = S(mat)
    c = o.skirt(label, m, fabric="wool", waist=z, hem=hem, ease=1.6, flare=flare, full=(1.05, 1.16), **kw)
    soften(o, c)
    l = (Z(z) - Z(hem)) / CM
    fall(o, at, Z(z) - .02, l + 2, (17, 25), [(0, 0), (.05, .5), (.3, .9), (.5, .45), (.72, .95), (.95, .5), (1, .1)], m, lift=.35, label=label, wave=.7, drop=(3, -1), fringe=fringe, fringe_mat="wool " + scol(mat if "#" in mat else "wool #5a2a24"))
    if fringe:
        edge_fringe(o, c, "hem", fringe, S("wool " + scol(mat if "#" in mat else "wool #5a2a24")), gap=.8, r=.13)
    o.bundle(o.spot(np.linspace(-180, 180, 30, endpoint=False), Z(z) + .02)[0], m, 1.7, folds=4, closed=True, label=label, flat=.5)
    if belt:
        o.belt(Z(z) - .08, 4.5, S(belt))
        o.put(buckle(5.4, 5.2).scale(CM), 4, Z(z) - .08, label="belt", lift=.35)
    return c


def hei_tiki(h=8.0, mat="jade #3f6e52", eye="shell #cfe0d4"):
    """the greenstone neck pendant, h cm high: back on x = 0, looking +X"""
    from .sdf import Sculpt
    s = Sculpt(sym=True)
    k = h / 8.0
    s.ell((.35, 0, 2.2), (.62, 1.75, 1.55), k=.15)              # head
    s.ell((.35, 1.15, 2.95), (.5, .75, .7), k=.35)
    s.ell((.35, 0, -.9), (.55, 1.25, 1.5), k=.3)                # trunk
    s.cap((.45, 1.35, .5), (.55, 1.95, -.6), .42, .36, k=.18)   # arms, hands on the thighs
    s.cap((.55, 1.95, -.6), (.62, 1.15, -1.5), .36, .30, k=.12)
    s.cap((.45, .8, -2.0), (.45, 1.85, -2.5), .52, .42, k=.2)   # drawn-up legs
    s.cap((.45, 1.85, -2.5), (.5, .55, -3.3), .42, .32, k=.15)
    s.cut("cap", (1.0, -.9, 1.35), (1.0, .9, 1.35), .20, .20)   # mouth
    s.cut("cap", (1.05, .75, -.7), (1.05, .95, -1.1), .16, .12)
    p = s.mesh(h=.12).mat(S(mat))
    e = lathe([(.30, .34), (.42, .42), (.62, .42), (.74, .30), (.80, .0)], 20, S(eye)).rot("y", 90)
    d = lathe([(0, .3), (.30, .32)], 16, "horn #1a1512").rot("y", 90)
    for sg in (1, -1):
        p = p + e.move(.62, .82 * sg, 2.35) + d.move(.62, .82 * sg, 2.35)
    p = p + ring_(.42, .16, S(mat)).move(.35, 0, 4.0)
    return p.scale(k).scale(CM)


def ring_(r, t, m):
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    return tube(np.stack([0 * a, r * np.cos(a), r * np.sin(a)], 1), t, 8, m, closed=True, caps=False)


def pendant(o, part=None, drop=9.75, cord="rope #5a4a30", r=.16, label="pendant"):
    """a pendant (default the hei-tiki) on a cord round the neck; drop: height of its upper end"""
    z = drop
    P = [(1.02, .06, z), (.98, .42, z + .45), (.62, .8, 10.55), (.0, .95, 10.95), (-.5, .5, 11.1), (-.55, 0, 11.12), (-.5, -.5, 11.1), (.0, -.95, 10.95), (.62, -.8, 10.55), (.98, -.42, z + .45), (1.02, -.06, z)]
    o.cord(P, r, S(cord), label=label)
    q = part or hei_tiki()
    top = q.v[:, 2].max()
    o.put(q.move(0, 0, -top), 0, z + .03, label=label, lift=.15, upright=.35)


def ear_pendant(side=1, mat="jade #3f6e52", l=6.0):
    """kuru, a straight greenstone drop for one ear: a Part for the head bone"""
    p = tube([(0, 0, 0), (0, 0, -l * .5), (0, 0, -l)], [.28, .34, .3], 8, S(mat)).scale((.6, 1, 1)) + ring_(.3, .06, "rope #2a2018").move(0, 0, .25)
    from . import head
    p.v = head.place(p.v + (-.5, side * 8.3, -3.4))
    return p.skin("Head")


def headband(mat="taniko size=.55", z=(5.3, 8.6), feathers=0, feather="#17161a", tip="#ece8dc", at=145, fit=(1, 1), lift=.55, seed=0):
    """taniko band round the head (tipare), with n huia or white feathers standing behind. Heights in cm over the ear holes. Returns a Part for f.add(part, "headband") (bone Head)"""
    from . import head
    a = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    try:
        from .headgear import skull                               # exact outline when headgear offers it
    except ImportError:
        skull = None
    rows = []
    for t in np.linspace(0, 1, 5):
        h = z[0] + (z[1] - z[0]) * t
        q = np.sqrt(np.clip(1 - ((h - 4.6) / 9.2) ** 2, .05, 1))
        c = np.cos(a)
        rx = np.where(c > 0, 9.3 * fit[0], 10.2 * fit[0]) * q
        up = h + 1.2 * c
        rows.append(np.stack([-1.0 + (rx + lift) * c, (7.75 * fit[1] * q + lift) * np.sin(a), up], 1))
    V = np.array(rows)
    p = thicken(grid(V, wrap=True, mat=S(mat)), .25, 0)
    for V_ in (V[0], V[-1]):
        p = p + tube(V_ * (1.012, 1.012, 1), .22, 6, S("rope #b59d63"), closed=True, caps=False)
    r = RNG(seed)
    for i in range(feathers):
        q = np.radians(at + 14 * (i - (feathers - 1) / 2))
        b = np.array([-1.0 - 10.4 * abs(np.cos(q)) * np.sign(-np.cos(q)), 8.4 * np.sin(q), (z[0] + z[1]) / 2 - .5])
        n = unit(np.array([np.cos(q), np.sin(q), 0]))
        p = p + plume(16 + 2 * r.uniform(-1, 1), 3.2, feather, tip).aim_(n * .22 + (0, 0, 1), n).move(*(b + n * .5))
    p.v = head.place(p.v)
    p.uv = p.uv * CM
    return p.skin("Head")


class _Aim(Part):
    pass


def plume(l=16, w=3.2, color="#17161a", tip=None, curve=.12):
    """one feather standing up along +Z, flat side to +X, root at the origin (cm)"""
    n = 12
    t = np.linspace(0, 1, n)
    wd = w / 2 * np.interp(t, [0, .12, .25, .6, .88, 1], [.05, .1, .7, 1, .85, .1])
    X = np.stack([np.stack([-curve * l * t ** 2 + .12 * w * np.abs(u) * 0, u * wd, l * t], 1) for u in np.linspace(-1, 1, 5)], 1)
    uv = np.stack([np.repeat(t[:, None], 5, 1), np.repeat(np.linspace(-1, 1, 5)[None], n, 0)], -1)
    p = grid(X, mat="feather %s%s" % (color, " tip=" + tip if tip else ""), uv=uv)
    q = tube(np.stack([-curve * l * t ** 2 + .02, 0 * t, l * t - .8 * (t == 0)], 1), .13 * (1 - .6 * t), 6, "horn #d8d0bc")
    p = p + p.copy().move(-.04, 0, 0).flip() + q

    def aim_(up, out):
        z = unit(up)
        y = unit(np.cross(z, out))
        x = np.cross(y, z)
        m = np.eye(4)
        m[:3, :3] = np.stack([x, y, z], 1)
        return p.xf(m)
    p.aim_ = aim_
    return p


# ================================================================ whole men
SETS = {}


def dress_as(*names):
    def put(fn):
        for n in names:
            SETS[n] = fn
        return fn
    return put


def wear(o, name, **kw):
    """dresses Outfit o completely (without head, hat, hands, feet and weapons); names: sorted(SETS). kw: what the function of the set takes"""
    if name not in SETS:
        raise ValueError("no set '%s'. Known: %s" % (name, ", ".join(sorted(SETS))))
    return SETS[name](o, **kw)


@dress_as("montagnard")
def _montagnard(o, tunic=True, basket=True, cloth="jarai", **kw):
    c = loincloth(o, cloth)
    if tunic:
        c = highland_tunic(o, **kw)
    if basket:
        back_basket(o)
    return c


@dress_as("hoa mai", "nguyen musketeer")
def _hoa_mai(o, coat="cotton #232c4a", border="cotton #9c1f1c", trousers_="cotton #ddd7c8", wraps="cotton #232c4a", badge="勇", sash_="silk #9c1f1c"):
    trousers(o, trousers_, "tucked")
    leg_wraps(o, wraps)
    c = ngu_than(o, coat, hem=5.6, trim=border, flare=6)
    chest_badge(o, c, badge, 7.5, z=9.15)
    chest_badge(o, c, badge, 8.0, back=True)
    sash(o, sash_)
    return c


@dress_as("giao spearman", "nguyen spearman")
def _giao(o, coat="cotton #9c1f1c", border="cotton #d9a92e", frock="cotton #232c4a", wraps="cotton #232c4a", badge="兵"):
    trousers(o, "cotton #ddd7c8", "tucked")
    leg_wraps(o, wraps)
    c = soldier_frock(o, frock, border=coat, hem=5.7, badge=badge, open_=(.1, .8), sleeve=.42)
    sash(o, coat, ends=(34, 26))
    return c


@dress_as("ky binh", "nguyen horseman")
def _ky_binh(o, coat="cotton #8f1f1c", border="cotton #d9a92e", under="cotton #232c4a", trousers_="cotton #ddd7c8", wraps="cotton #232c4a", badge="兵", sash_="silk #d9a92e"):
    trousers(o, trousers_, "tucked")
    leg_wraps(o, wraps)
    ngu_than(o, under, hem=6.4, vents=False, seams=False, button="cotton #1a1c2a")
    c = soldier_frock(o, coat, border=border, border_w=3.6, hem=6.1, badge=badge, open_=(.1, 1.5), sleeve=.40, arm=(4, 6, 6))
    sash(o, sash_, ends=(24, 18), at=52)
    return c


@dress_as("tay son")
def _tay_son(o, coat="cotton #a3241c", wraps="cotton #3a2a22", bare=False):
    trousers(o, "cotton #3a3230", "tucked" if not bare else "knee")
    if not bare:
        leg_wraps(o, wraps)
    c = giao_linh(o, coat, hem=6.0, band="cotton #2a2320", arm=(3, 3.5, 3))
    sash(o, "cotton #d9a92e", ends=(30, 24))
    return c


@dress_as("huong binh", "village guard")
def _huong_binh(o, coat="cotton #4a3428", trousers_="cotton #d8d0be", bare=False):
    if bare:
        loincloth(o, "cotton #5b3626", front=26, back=0, fringe=0)
        c = ba_ba(o, coat, open_=1.5, pockets=False, hem=7.1)
    else:
        trousers(o, trousers_, "calf")
        c = ngu_than(o, coat, hem=5.7, button="cotton #2a2018", flare=5)
        sash(o, "cotton #7a5a3a", ends=(24, 18), height=6)
    return c


@dress_as("linh tap", "tirailleur")
def _linh_tap(o, coat="cotton #243050", trousers_=None, sash_="cotton #a81f1c", wraps="cotton #243050", trim=RED, bandolier_=True):
    trousers(o, trousers_ or coat, "tucked" if wraps else "wide")
    if wraps:
        leg_wraps(o, wraps, ties=None)
    c = linh_tap(o, coat, trim=trim)
    sash(o, sash_, height=10, ends=(26, 20), at=62)
    if bandolier_:
        o.belt(7.92, 4.5, "leather #2a1a12")
        for a in (24, -24):
            o.put(pouch(9.5, 4, 8.5, "leather #2a1a12").scale(CM), a, 7.88, label="pouches", lift=.5)
        o.put(buckle(5.2, 5.2).scale(CM), 0, 7.92, label="belt", lift=.35)
    return c


@dress_as("black flag")
def _black_flag(o, coat="cotton #1b1c24", trousers_="cotton #23263a", sash_="cotton #1b1b1f", border=None, badge=None, wraps="cotton #1b1c24", leader=False):
    trousers(o, trousers_, "tucked" if not leader else "wide")
    if not leader:
        leg_wraps(o, wraps, ties=None)
    if leader:
        c = ngu_than(o, "brocade #2a2430", hem="calf", arm=(3, 5, 8))
        o.beads([(1.0, 0, 8.6), (1.05, .45, 9.2), (.75, .75, 10.2), (0, 1.0, 10.95), (-.45, .5, 11.1), (-.45, -.5, 11.1), (0, -1.0, 10.95), (.75, -.75, 10.2), (1.05, -.45, 9.2)], .75, "bone")
        return c
    c = ba_ba(o, coat, hem=6.7, collar=True, buttons=6, pockets=False)
    if border:
        for e in ("front", "hem", "cuff"):
            o.trim(c, e, S(border), 3, inset=.1)
    if badge:
        chest_badge(o, c, badge, 8)
    sash(o, sash_, height=9, ends=(24, 0), at=70)
    bandolier(o, 1, n=6, box=False)
    return c


@dress_as("can vuong")
def _can_vuong(o, coat="cotton #1c1b20", trousers_="cotton #d8d0be", hem=5.0, sash_="cotton #5b3626"):
    trousers(o, trousers_, "wide")
    c = ngu_than(o, coat, hem=hem, arm=(3, 3.5, 3.5), full=(1.16, 1.2, 1.3), ease=dict(chest=3.4, waist=5, hip=6))
    if sash_:
        sash(o, sash_, height=6, ends=(24, 20), at=40)
    return c


@dress_as("du kich", "ba ba")
def _du_kich(o, coat="cotton #1b1a1d", scarf="ran", trousers_=None, roll=0):
    trousers(o, trousers_ or coat, "wide" if not roll else "calf", roll=roll)
    c = ba_ba(o, coat)
    if scarf:
        neck_scarf(o, scarf)
    return c


@dress_as("peasant")
def _peasant(o, coat="cotton #5b3626", trousers_="cotton #3a2a22", torn=True, seed=0):
    trousers(o, trousers_, "knee", roll=3)
    c = ba_ba(o, coat, open_=1.0, sleeve=.62, roll=3)
    if torn:
        patches(o, c, 3, ["cotton #6d4a36", "cotton #3a2a22"], seed)
    return c


@dress_as("istinggar", "mataram")
def _istinggar(o, cloth="parang #2b1d18 #dfcda2 #8a5a30 size=.7", sash_="cotton #8a1f1c", jacket_=None, trousers_="cotton #1d1c22"):
    trousers(o, trousers_, "knee", trim="gold" if jacket_ else None, trim_w=.8)
    c = kain(o, cloth, hem=4.9, lift_front=6, flare=4)
    sabuk(o, sash_, z=(7.6, 8.7), epek="leather #2a1a12", border=None, buckle="brass", end=34)
    if jacket_:
        c = sikepan(o, jacket_, trim=None, open_=(3, 7), button="brass", hem=8.1)
    return c


@dress_as("telik sandi", "javanese spy")
def _telik(o, jacket_="lurik rows=tumenggungan", cloth="parang #2b1d18 #a98a5c #6a4426 size=.7", trousers_="cotton #1d1c22", sash_="cotton #4a3a2a", shawl="lurik rows=brown"):
    trousers(o, trousers_, "knee")
    kain(o, cloth, hem=4.9, lift_front=8, flare=4, edge=None)
    sabuk(o, sash_, z=(7.6, 8.6), epek="leather #2a1a12", border=None, buckle="brass", end=26)
    c = sikepan(o, jacket_, trim=None, open_=(2.6, 6), button="horn", hem=8.05, buttons=5, collar=2.6) if jacket_ else None
    if shawl:
        sampir(o, shawl, side=-1, width=10)
    return c


@dress_as("desa guard", "ronda")
def _desa(o, cloth="lurik rows=tumenggungan", jacket_="lurik rows=brown", trousers_="cotton #1f1d20", bare=False):
    trousers(o, trousers_, "knee", band=bare)
    c = None
    if not bare:
        c = ba_ba(o, jacket_, open_=2.6, buttons=0, pockets=False, hem=7.0, sleeve=.9)
    sash(o, "cotton #5a4632", height=6, ends=(20, 0), at=60)
    sampir(o, cloth, side=1, width=15, folds=6, depth=1.3)
    return c


@dress_as("laskar", "diponegoro")
def _laskar(o, robe="cotton #e2dccd", hem=4.3, sash_="cotton #2f4a3a", shawl="lurik rows=#d8ceb4:1.2,#8a6a44:.3,#d8ceb4:.5,#3c5a4a:.3", trousers_="cotton #d8d0be"):
    trousers(o, trousers_, "straight")
    c = jubah(o, robe, hem=hem)
    sabuk(o, sash_, z=(7.7, 8.6), epek="leather #2a1a12", border=None, buckle="brass", end=40)
    if shawl:
        sampir(o, shawl, side=-1)
    return c


@dress_as("bulkiyo")
def _bulkiyo(o, coat="broadcloth #3a2a4a", shirt_="cotton #e2dccd", **kw):
    trousers(o, "cotton #d8d0be", "tucked")
    undershirt(o, shirt_)
    kain(o, "semen #ddcfa8 #3a241a #8f5f34", hem=4.8, lift_front=8, pleats=6, flare=5)
    sabuk(o, "cotton #7a1f1c", z=(7.6, 8.7), end=30)
    return jubah(o, coat, hem=5.4, open_=4, belt=False, collar=0, trim="silk #d8c89a", arm=(3, 5, 7), **kw)


@dress_as("regent", "noble rider")
def _regent(o, coat="velvet #1c1a26", cloth="semen #ddcfa8 #3a241a #8f5f34 size=1.3", trousers_="cindhe size=.8"):
    trousers(o, trousers_, "slim", trim="gold")
    dodot(o, cloth, hem="knee")
    sabuk(o, "cindhe", z=(7.65, 8.6), end=36)
    c = sikepan(o, coat, trim="gold", trim_w=2.2, open_=(1.2, 3.5), braid=0, buttons=9, hem=8.05)
    for s in (1, -1):                                           # gold embroidery beside the front
        o.flat(c, (s * 5.6, s * 3.8), (s * 10.5, s * 8.5), 8.0, 10.2, S("songket #1c1a26 gold=1 kind=velvet size=.55"), lift=.04, thick=.1)
    return c


@dress_as("prajurit", "surakarsa pikeman")
def _prajurit(o, name="mantrijeron", **kw):
    return bregada(o, name, **kw)


for _n in BREGADA:
    SETS.setdefault(_n, functools.partial(lambda o, name, **kw: bregada(o, name, **kw), name=_n))


@dress_as("hizbullah")
def _hizbullah(o, shirt_="cotton #cfc8b4", trousers_="cotton #8a7f5e", sarong=None, sash_=None, **kw):
    trousers(o, trousers_, "straight" if not sarong else "knee")
    c = shirt(o, shirt_, tucked=not sarong, collar=(3, 6), open_=4, pockets=2, **kw)
    if sarong:
        kain(o, sarong, hem=4.6, pleats=0)
    o.belt(8.0, 4.5, "leather #3a2416")
    if sash_:
        o.sling(1, -80, 7.4, 5, S(sash_))
    return c


@dress_as("peta")
def _peta(o, mat="cotton #6f6a46", wraps="wool #7a7450", rank="cotton #a3241c"):
    trousers(o, mat, "tucked")
    leg_wraps(o, wraps, ties=None)
    c = shirt(o, mat, hem=6.9, collar=(3.2, 6.5), open_=2, buttons=5, button="brass", pockets=4, ease=dict(chest=2.4, waist=2.4, hip=3))
    for s in (1, -1):
        B = o.front(c, np.linspace(s * 4.2, s * 8.2, 6) * CM, 10.62 - .0 * s)
    o.belt(8.0, 5, "leather #4a2e1b")
    for a in (28, -28):
        o.put(pouch(12, 4.8, 9, "leather #4a2e1b").scale(CM), a, 7.93, label="pouches", lift=.5)
    o.put(buckle(5.6, 5.6).scale(CM), 0, 8.0, label="belt", lift=.35)
    return c


@dress_as("pemuda")
def _pemuda(o, shirt_="cotton #cfc8b4", shorts="cotton #6d6548", bare=False, band=None, torn=True, **kw):
    trousers(o, shorts, "shorts", band=bare)
    c = None
    if not bare:
        c = shirt(o, shirt_, hem=6.95, sleeve=.46, open_=5, collar=(2.8, 6), pockets=1, buttons=4, **kw)
        if torn:
            patches(o, c, 2, ["cotton #a89e86"], 3)
    o.belt(8.02, 4, "leather #4a3220")
    return c


@dress_as("tutei", "maori scout")
def _tutei(o, length=36, cape="pake", over="left", belt="mat #231e1a #d6c69c size=.8", **kw):
    piupiu(o, length, **{**dict(pattern="plain", colors=("#bfa467", "#25201b"), belt=None), **kw})
    waistband(o, belt, 8.0, 7, .6)
    if cape:
        return cloak(o, cape, over, hem=5.6 if over != "both" else 6.2)
    pendant(o)


@dress_as("nga puhi musketeer", "nga puhi")
def _nga_puhi(o, cloak_="korowai", over="left", belts=2, hem="knee", **kw):
    rapaki(o, hem=4.4, belt=None)
    waistband(o, "taniko", 8.1, 8, .5)
    c = cloak(o, cloak_, over, hem=hem, **kw)
    if belts:
        hamanu(o, 0, 12, 7.75)
    if belts > 1:
        hamanu(o, 1, h=9.1, full=.8, seed=2)
    pendant(o)
    return c


@dress_as("toa")
def _toa(o, cloak_=None, **kw):
    maro(o, back=40, belt_w=11, **kw)
    if cloak_:
        cloak(o, cloak_)
    pendant(o)


@dress_as("pa defender")
def _pa(o, cloak_="kaitaka", over="left", kilt="whatu", **kw):
    rapaki(o, kilt, hem="knee", length=16, row=6, tag=("#bfa467", "#a8794a", "#25201b"))
    return cloak(o, cloak_, over=over, **{**(dict(mat="whatu #9a4a30", hem="hip", border_w=6) if cloak_ == "kaitaka" else {}), **kw}) if cloak_ else None


@dress_as("kingitanga")
def _kingitanga(o, waistcoat_="wool #26231f", kilt="plaid #8e2b2b #2f4536 #1b1a1c #6a2420", shirt_="lurik rows=#d8d2c2:.9,#3b5a86:.14,#d8d2c2:.3,#3b5a86:.14", shawl=None, belts=2):
    if shirt_:
        shirt(o, shirt_, collar=(2.4, 0), sleeve=.60, roll=4, open_=3, hem=6.8)
    shawl_kilt(o, kilt)
    c = waistcoat(o, waistcoat_, buttons=6) if waistcoat_ else None
    if shawl:
        cloak(o, "shawl", mat=shawl)
    for i in range(belts):
        hamanu(o, 1 - 2 * i, h=8.5, full=.55, seed=i)
    return c


@dress_as("te kooti rider")
def _te_kooti(o, coat="wool #a3262a", trousers_="cotton #cfc3a2", belts=2, kilt=None):
    trousers(o, trousers_, "calf", roll=4)
    c = shirt(o, coat, collar=(2.6, 0), open_=2, hem=6.9, buttons=4)
    if kilt:
        shawl_kilt(o, kilt, hem=4.6)
    else:
        o.belt(7.95, 5, "leather #222021")
        o.put(buckle(6, 4.4).scale(CM), 0, 7.95, label="belt", lift=.35)
    for i in range(belts):
        hamanu(o, 1 - 2 * (i % 2), h=8.7, seed=i)
    return c


@dress_as("pai marire")
def _pai_marire(o, shirt_="cotton #ded8c8", kilt=None, trousers_="cotton #a68a5e", cape="pigeon", sash_="wool #a3262a", **kw):
    if not kilt:
        trousers(o, trousers_, "slim")
    c = shirt(o, shirt_, collar=(2.6, 0), open_=6, hem=6.8, tucked=not kilt, arm=(4, 5, 3), full=(1.12, 1.25, 1.1))
    if kilt:
        shawl_kilt(o, kilt, hem=4.4)
    if sash_:
        sash(o, sash_, 8.0, 15, (34, 26), 66)
    if cape:
        cloak(o, cape, **{**dict(hem="rib", pattern="bands", colors=("#3c5c58", "#ece9df", "#2f4a5e", "#a4482a"), border=None), **kw})
    hamanu(o, 0, -8, 7.85)
    return c


@dress_as("gate pa toa", "gate pa")
def _gate_pa(o, waistcoat_=None, kilt=None, belts=1):
    c = shawl_kilt(o, kilt, hem=4.5) if kilt else rapaki(o, "whatu #7d4a2c #5a3420", hem=4.5, tag=("#7d4a2c", "#6d4026", "#1f1b18"))
    if waistcoat_:
        c = waistcoat(o, waistcoat_)
    if belts:
        hamanu(o, 0, 0, 7.8, mat="leather #4a3022")
    if belts > 1:
        hamanu(o, -1, mat="leather #4a3022", full=.7)
    pendant(o)
    return c


@dress_as("parihaka")
def _parihaka(o, shirt_="wool #d9cfb5", trousers_="wool #7a6a52", waistcoat_="wool #2a2725", apron="wool #8d8a84"):
    trousers(o, trousers_, "calf", roll=4)
    shirt(o, shirt_, collar=(2.2, 0), sleeve=.50, roll=4, open_=3, tucked=True)
    c = waistcoat(o, waistcoat_, buttoned=True, chain="brass") if waistcoat_ else None
    if apron:
        c = shawl_kilt(o, apron, hem=5.1, z=7.9, fringe=0, belt=None)
        o.trim(c, "hem", S("wool #8a2a26"), 3, inset=3, thick=.05, fold=False)
    return c


def names():
    return sorted(SETS)
