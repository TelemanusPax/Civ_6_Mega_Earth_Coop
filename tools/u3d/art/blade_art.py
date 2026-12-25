"""Draws the ornaments and shield paintings used by kit/blade.py -> art/bl_*.png. Run with the system Python: python blade_art.py [names]
Tiles repeat without a seam; white = raised or gold."""
import math, os, sys
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__))
S = 2048


class Tile:
    """grey drawing that repeats at its borders; units 0..1"""

    def __init__(self, s=S):
        self.s, self.im = s, Image.new("L", (s, s), 0)

    def _all(self, fn):
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                fn(i * self.s, j * self.s)

    def line(self, P, w, c=255):
        """w: width, one number or one per point"""
        P = np.asarray(P, float) * self.s
        w = np.broadcast_to(np.asarray(w, float) * self.s / 2, (len(P),))
        d = ImageDraw.Draw(self.im)

        def go(ox, oy):
            if P[:, 0].max() + ox < -60 or P[:, 0].min() + ox > self.s + 60 or P[:, 1].max() + oy < -60 or P[:, 1].min() + oy > self.s + 60:
                return
            for (x0, y0), (x1, y1), r in zip(P[:-1], P[1:], w):
                d.line((x0 + ox, y0 + oy, x1 + ox, y1 + oy), fill=c, width=max(1, int(2 * r)))
            for (x, y), r in zip(P, w):
                d.ellipse((x - r + ox, y - r + oy, x + r + ox, y + r + oy), fill=c)
        self._all(go)

    def poly(self, P, c=255):
        P = np.asarray(P, float) * self.s
        d = ImageDraw.Draw(self.im)
        self._all(lambda ox, oy: d.polygon([(x + ox, y + oy) for x, y in P], fill=c))

    def dot(self, x, y, r, c=255):
        x, y, r = x * self.s, y * self.s, r * self.s
        d = ImageDraw.Draw(self.im)
        self._all(lambda ox, oy: d.ellipse((x - r + ox, y - r + oy, x + r + ox, y + r + oy), fill=c))

    def save(self, name, soft=1.5, size=1024):
        a = np.asarray(self.im)
        a = np.tile(a, (3, 3))[self.s - 64:2 * self.s + 64, self.s - 64:2 * self.s + 64]
        im = Image.fromarray(a).filter(ImageFilter.GaussianBlur(soft)).crop((64, 64, self.s + 64, self.s + 64)).resize((size, size), Image.LANCZOS)
        im.save(os.path.join(HERE, name + ".png"), optimize=True)
        print(name)


def leaf(x, y, a, l, w, n=14):
    """pointed leaf from (x, y) in direction a"""
    t = np.linspace(0, 1, n)
    h = w * np.sin(np.pi * t ** .75) * (1 - .25 * t)
    c, s = math.cos(a), math.sin(a)
    up = [(x + c * l * u - s * v, y + s * l * u + c * v) for u, v in zip(t, h)]
    dn = [(x + c * l * u + s * v, y + s * l * u - c * v) for u, v in zip(t, h)]
    return up + dn[::-1]


def rose(T, x, y, r, n=6, a=0.0):
    for k in range(n):
        T.poly(leaf(x, y, a + k * 2 * math.pi / n, r, r * .36))
    T.dot(x, y, r * .27, 0)
    T.dot(x, y, r * .17)


def scroll():
    """scrolling vine: gold inlay, engraving, embossed silver"""
    T, n = Tile(), 4
    cell = 1 / n
    for j in range(n):
        for i in range(n):
            sg = 1 if (i + j) % 2 else -1
            cx, cy = (i + .5) * cell, (j + .5) * cell
            t = np.linspace(0, 1, 90)
            r = cell * (.52 * (1 - t) ** .8 + .13)
            a = math.pi * (0 if sg > 0 else 1) + sg * t * 2 * math.pi * 1.35
            X, Y = cx + r * np.cos(a), cy + r * np.sin(a)
            T.line(np.stack([X, Y], 1), .0085 * (1 - .45 * t))
            for k in range(6, 84, 9):                           # leaves on both sides of the vine
                d = math.atan2(Y[k + 1] - Y[k], X[k + 1] - X[k])
                for side in (-1, 1):
                    if side * sg < 0 and k > 50:
                        continue
                    T.poly(leaf(X[k], Y[k], d + side * .95, cell * (.17 - .0009 * k), cell * .042))
            rose(T, cx, cy, cell * .115, 6, .3 * (i + 2 * j))
    T.save("bl_scroll")


def band():
    """a border: wavy vine between two lines, for mounts (repeats along x; y 0..1 is one band)"""
    T = Tile()
    for y in (.04, .96):
        T.line([(-.1, y), (1.1, y)], .05)
    x = np.linspace(-.2, 1.2, 400)
    T.line(np.stack([x, .5 + .20 * np.sin(x * 4 * 2 * math.pi)], 1), .035)
    for k in range(8):
        cx = (k + .5) / 8
        up = 1 if k % 2 == 0 else -1
        T.poly(leaf(cx - .045, .5 - up * .05, -up * 1.2, .30, .055))
        T.poly(leaf(cx + .045, .5 - up * .05, -up * 1.94, .30, .055))
        T.dot(cx, .5 - up * .30, .05)
    T.save("bl_band", size=512)


def chip():
    """chip carving: rows of triangles, lozenges and zigzags"""
    T, y = Tile(), 0.0
    h = 1 / 8
    for r in range(8):
        y, k = r * h, r % 4
        T.line([(-.1, y), (1.1, y)], .008)
        n = 16
        for i in range(n):
            x, w = i / n, 1 / n
            if k == 0:
                T.poly([(x + .1 * w, y + h * .86), (x + .9 * w, y + h * .86), (x + .5 * w, y + h * .18)])
            elif k == 1:
                T.line([(x, y + h * .2), (x + w / 2, y + h * .8), (x + w, y + h * .2)], .010)
                T.line([(x, y + h * .5), (x + w / 2, y + h * 1.0), (x + w, y + h * .5)], .005)
            elif k == 2:
                T.poly([(x + .5 * w, y + .14 * h), (x + .92 * w, y + .5 * h), (x + .5 * w, y + .86 * h), (x + .08 * w, y + .5 * h)])
                T.dot(x + .5 * w, y + .5 * h, .10 * h, 0)
            else:
                for q in (.25, .5, .75):
                    T.line([(x + .15 * w, y + h * (q - .12)), (x + .85 * w, y + h * (q + .12))], .006)
    T.save("bl_chip")


def koru():
    """Maori rauponga: spirals of parallel ridges with notched rows between them"""
    T, n = Tile(), 3
    c = 1 / n
    for j in range(n):
        for i in range(n):
            cx, cy = (i + .5) * c, (j + .5) * c
            sg = 1 if (i + j) % 2 else -1
            for arm in (0, 1):
                t = np.linspace(0, 1, 150)
                r = c * (.04 + .44 * t)
                a = arm * math.pi + sg * t * 2 * math.pi * 1.6
                X, Y = cx + r * np.cos(a), cy + r * np.sin(a)
                T.line(np.stack([X, Y], 1), .012)
                r2 = r + c * .062
                X2, Y2 = cx + r2 * np.cos(a), cy + r2 * np.sin(a)
                for k in range(20, 148, 3):                     # pakati notches
                    d = a[k]
                    p, q = .020 * c / .33, .35
                    T.line([(X2[k] - p * math.cos(d + q), Y2[k] - p * math.sin(d + q)), (X2[k] + p * math.cos(d + q), Y2[k] + p * math.sin(d + q))], .0065)
            T.dot(cx, cy, c * .05)
    T.save("bl_koru")


def pierce():
    """pierced sheet silver: rosettes, crescents and dots cut out (black = hole)"""
    T, n = Tile(), 4
    T.im.paste(255, (0, 0, S, S))
    c = 1 / n
    for j in range(n):
        for i in range(n):
            x, y = (i + .5) * c, (j + .5) * c
            if (i + j) % 2 == 0:
                for k in range(8):
                    T.poly(leaf(x + .02 * c * math.cos(k * math.pi / 4), y + .02 * c * math.sin(k * math.pi / 4), k * math.pi / 4, c * .24, c * .055), 0)
                T.dot(x, y, c * .055, 0)
                for k in range(4):
                    a = (k + .5) * math.pi / 2
                    u, v = x + c * .38 * math.cos(a), y + c * .38 * math.sin(a)
                    T.dot(u, v, c * .105, 0)
                    T.dot(u - c * .05 * math.cos(a), v - c * .05 * math.sin(a), c * .085, 255)
            else:
                for k in range(4):
                    a = k * math.pi / 2
                    u, v = x + c * .21 * math.cos(a), y + c * .21 * math.sin(a)
                    T.poly([(u + c * .13 * math.cos(a + q), v + c * .13 * math.sin(a + q)) for q in (0, 1.9, -1.9)], 0)
                    T.dot(x + c * .34 * math.cos(a + .785), y + c * .34 * math.sin(a + .785), c * .062, 0)
                    T.dot(x + c * .16 * math.cos(a + .785), y + c * .16 * math.sin(a + .785), c * .035, 0)
                T.poly([(x + c * .07 * math.cos(q * math.pi / 2), y + c * .07 * math.sin(q * math.pi / 2)) for q in range(4)], 0)
    for i in range(2 * n):
        for j in range(2 * n):
            T.dot((i + .0) * c / 2, (j + .0) * c / 2, c * .022, 0)
    T.save("bl_pierce")

# ---------------------------------------------------------------- round paintings: colour pictures 0..1 on the shield
class Pic:
    def __init__(self, bg, s=2048):
        self.s, self.im = s, Image.new("RGB", (s, s), bg)
        self.d = ImageDraw.Draw(self.im)

    def xy(self, P):
        return [((x * .5 + .5) * self.s, (.5 - y * .5) * self.s) for x, y in P]       # -1..1, y up

    def poly(self, P, c):
        self.d.polygon(self.xy(P), fill=c)

    def line(self, P, w, c):
        Q = self.xy(P)
        r = w * self.s / 4
        self.d.line(Q, fill=c, width=max(1, int(2 * r)), joint="curve")
        for x, y in (Q[0], Q[-1]):
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=c)

    def dot(self, x, y, r, c, ry=None):
        (X, Y), = self.xy([(x, y)])
        a, b = r * self.s / 2, (ry or r) * self.s / 2
        self.d.ellipse((X - a, Y - b, X + a, Y + b), fill=c)

    def ring(self, r0, r1, c, x=0, y=0):
        t = np.linspace(0, 2 * math.pi, 200)
        self.poly([(x + r1 * math.cos(a), y + r1 * math.sin(a)) for a in t] + [(x + r0 * math.cos(a), y + r0 * math.sin(a)) for a in t[::-1]], c)

    def fan(self, r0, r1, a0, a1, c, n=30):
        t = np.radians(np.linspace(a0, a1, n))
        self.poly([(r1 * math.cos(a), r1 * math.sin(a)) for a in t] + [(r0 * math.cos(a), r0 * math.sin(a)) for a in t[::-1]], c)

    def worn(self, amount=.35, seed=0, tone=(200, 180, 140), rough=6.0):
        """rubs the paint away in blotches and gives every colour a brushed unevenness"""
        g = np.random.default_rng(seed)
        a = np.asarray(self.im, float)
        f = 0
        for k, w in ((8, .5), (24, .3), (90, .3), (400, .25)):
            q = Image.fromarray((g.random((k, k)) * 255).astype(np.uint8)).resize((self.s, self.s), Image.BICUBIC)
            f = f + (np.asarray(q, float) / 255 - .5) * w
        m = np.clip((f - .16 + amount * .22) * rough, 0, 1)[..., None] * amount
        a = a * (1 + f[..., None] * .35)
        self.im = Image.fromarray(np.clip(a * (1 - m) + np.array(tone, float) * m, 0, 255).astype(np.uint8))

    def save(self, name, size=1024):
        self.im.resize((size, size), Image.LANCZOS).save(os.path.join(HERE, name + ".png"), optimize=True)
        print(name)


def tiger():
    """face of a tiger on a Chinese rattan shield"""
    p = Pic((196, 142, 48))
    K, W, R, G = (24, 18, 14), (232, 222, 196), (168, 32, 22), (46, 96, 62)
    p.ring(.90, 1.2, R)
    p.ring(.865, .90, K)
    for s in (-1, 1):
        for k, (y, x0, x1, b) in enumerate(((.62, .36, .84, .16), (.42, .48, .92, .12), (.20, .56, .96, .04), (-.04, .60, .97, -.06), (-.28, .58, .94, -.14), (-.52, .50, .84, -.2))):   # stripes
            t = np.linspace(0, 1, 20)
            up = [(s * (x0 + (x1 - x0) * u), y + b * u + .055 * math.sin(math.pi * u ** .6)) for u in t]
            dn = [(s * (x0 + (x1 - x0) * u), y + b * u - .035 * math.sin(math.pi * u ** .6)) for u in t]
            p.poly(up + dn[::-1], K)
        p.poly([(s * .10, .50), (s * .30, .62), (s * .58, .50), (s * .60, .34), (s * .42, .42), (s * .20, .38)], K)       # brows
        p.poly([(s * .13, .50), (s * .30, .585), (s * .54, .49), (s * .54, .41), (s * .40, .47), (s * .20, .43)], G)
        p.dot(s * .33, .22, .185, K, .165)                       # eyes
        p.dot(s * .33, .22, .155, W, .135)
        p.dot(s * .30, .22, .075, R)
        p.dot(s * .30, .22, .050, K)
        p.dot(s * .28, .245, .016, W)
        p.poly([(s * .52, -.16), (s * .74, -.10), (s * .70, -.34), (s * .52, -.42)], W)                       # cheeks
        for q in range(4):
            p.line([(s * .30, -.30 - q * .035), (s * (.72 + .02 * q), -.24 - q * .10)], .012, K)          # whiskers
    p.poly([(-.12, .30), (.12, .30), (.20, -.08), (.12, -.14), (-.12, -.14), (-.20, -.08)], (214, 160, 62))
    p.poly([(-.24, -.06), (.24, -.06), (.17, -.20), (0, -.25), (-.17, -.20)], K)
    for s in (-1, 1):
        p.dot(s * .10, -.13, .045, R)
    p.poly([(-.58, -.34), (-.30, -.29), (0, -.33), (.30, -.29), (.58, -.34), (.50, -.62), (.24, -.76), (-.24, -.76), (-.50, -.62)], K)          # mouth
    p.poly([(-.52, -.38), (0, -.37), (.52, -.38), (.44, -.60), (.21, -.71), (-.21, -.71), (-.44, -.60)], R)
    p.poly([(-.15, -.71), (.15, -.71), (.17, -.55), (0, -.49), (-.17, -.55)], (205, 92, 80))
    for s in (-1, 1):
        p.poly([(s * .46, -.37), (s * .32, -.37), (s * .38, -.58)], W)
        p.poly([(s * .34, -.695), (s * .22, -.72), (s * .27, -.54)], W)
        for q in range(4):
            x = .04 + q * .075
            p.poly([(s * (x - .032), -.37), (s * (x + .032), -.37), (s * x, -.44)], W)
    p.line([(-.24, .80), (.24, .80)], .055, K)                   # the character for king
    p.line([(-.20, .69), (.20, .69)], .050, K)
    p.line([(-.24, .575), (.24, .575)], .055, K)
    p.line([(0, .80), (0, .575)], .055, K)
    p.worn(.45, 3, (150, 116, 62))
    p.save("bl_tiger")


def mughal():
    """gold on dark lacquer: sunburst, petals, leafy border, for steel or hide shields"""
    D, A, B = (20, 17, 16), (206, 158, 70), (150, 106, 44)
    p = Pic(D)

    def vine(r0, r1, n, c):
        m = (r0 + r1) / 2
        t = np.linspace(0, 2 * math.pi, 900)
        p.line([((m + (r1 - r0) * .30 * math.sin(n * a)) * math.cos(a), (m + (r1 - r0) * .30 * math.sin(n * a)) * math.sin(a)) for a in t], .010, c)
        for k in range(2 * n):
            a = (k + .5) * math.pi / n
            sg = 1 if k % 2 == 0 else -1
            x, y = (m - sg * (r1 - r0) * .10) * math.cos(a), (m - sg * (r1 - r0) * .10) * math.sin(a)
            for q in (-1, 0, 1):
                p.poly([(u, v) for u, v in leaf(x, y, a + (0 if sg > 0 else math.pi) + q * .8 + math.pi, (r1 - r0) * .36, (r1 - r0) * .075)], c)
            p.dot((m + sg * (r1 - r0) * .30) * math.cos(a), (m + sg * (r1 - r0) * .30) * math.sin(a), (r1 - r0) * .10, c)
    for r0, r1 in ((.965, 1.0), (.935, .950), (.760, .775), (.735, .750), (.325, .340)):
        p.ring(r0, r1, A)
    vine(.775, .935, 22, A)
    for k in range(16):                                          # long petals
        a = k * 22.5
        t = np.linspace(0, 1, 24)
        q = 9.6 * np.sin(np.pi * np.clip(t, 0, 1) ** .55) ** .8
        r = .35 + .37 * t
        out = [(rr * math.cos(math.radians(a + w)), rr * math.sin(math.radians(a + w))) for rr, w in zip(r, q)] + [(rr * math.cos(math.radians(a - w)), rr * math.sin(math.radians(a - w))) for rr, w in zip(r[::-1], q[::-1])]
        p.poly(out, B)
        c = np.mean(out, 0)
        p.poly([tuple(c + (np.array(o) - c) * .86) for o in out], D)
        ar = math.radians(a)
        for rr in (.44, .54, .63):
            for s in (-1, 1):
                p.poly(leaf(rr * math.cos(ar), rr * math.sin(ar), ar + s * .8, .075, .015), A)
        p.line([(.39 * math.cos(ar), .39 * math.sin(ar)), (.67 * math.cos(ar), .67 * math.sin(ar))], .007, A)
        rose_at(p, .70 * math.cos(math.radians(a + 11.25)), .70 * math.sin(math.radians(a + 11.25)), .034, A)
    for k in range(32):                                          # sun
        p.poly([(.31 * math.cos(math.radians(k * 11.25 + d)) * f, .31 * math.sin(math.radians(k * 11.25 + d)) * f) for d, f in ((-3.4, .52), (0, 1.0), (3.4, .52))], A)
    p.ring(0, .17, D)
    p.ring(.145, .160, A)
    rose_at(p, 0, 0, .13, A, 8)
    p.worn(.25, 5, (70, 56, 44))
    p.save("bl_mughal")


def rose_at(p, x, y, r, c, n=6):
    for k in range(n):
        p.poly(leaf(x, y, k * 2 * math.pi / n, r, r * .34), c)


def plains(kind):
    """painted rawhide"""
    H = (206, 182, 138)
    p = Pic(H)
    K, R, B, G, W, Y = (34, 28, 26), (152, 44, 30), (44, 74, 104), (54, 88, 66), (226, 214, 188), (198, 142, 44)
    t = np.linspace(0, 2 * math.pi, 60)
    if kind == "lakota":                                        # thunderbird under a dark sky with hail
        p.fan(0, 1.2, 0, 180, B)
        p.poly([(x, .02 + .035 * math.sin(x * 21)) for x in np.linspace(-1.1, 1.1, 90)] + [(1.1, -.05), (-1.1, -.05)], B)
        g = np.random.default_rng(4)
        for _ in range(46):
            a, r = g.random() * math.pi, .35 + .58 * g.random()
            p.dot(r * math.cos(a), .06 + r * math.sin(a) * .9, .017, W)
        p.poly([(-.05, .34), (.05, .34), (.13, .10), (.10, -.30), (.17, -.56), (-.17, -.56), (-.10, -.30), (-.13, .10)], K)                                     # body and tail
        p.dot(0, .40, .085, K)
        p.poly([(.05, .44), (.20, .38), (.06, .35)], K)
        p.dot(.03, .415, .015, R)
        for s in (-1, 1):
            p.poly([(s * .10, .22), (s * .40, .36), (s * .74, .28), (s * .78, .22), (s * .50, .14), (s * .11, .02)], K)
            for k in range(7):
                x = .27 + k * .078
                p.poly([(s * (x - .030), .20), (s * (x + .030), .20), (s * (x + .045), -.10 + .035 * k), (s * (x + .010), -.13 + .035 * k)], K)
            p.line([(s * .80, .20), (s * .88, .02), (s * .80, -.06), (s * .90, -.28)], .022, R)         # lightning
            p.line([(s * .06, -.54), (s * .10, -.66)], .02, K)
        for k in range(5):
            p.line([(-.12 + .06 * k, -.44), (-.14 + .07 * k, -.55)], .008, W)
        for k in range(9):
            p.poly([(-.8 + .2 * k - .055, -.72), (-.8 + .2 * k + .055, -.72), (-.8 + .2 * k, -.84)], R)
        p.ring(.93, 1.2, R)
    elif kind == "comanche":                                    # sun, bear paws, scalloped border
        p.ring(.80, 1.2, (150, 104, 40))
        p.ring(.77, .80, K)
        for k in range(24):
            a = math.radians(k * 15)
            p.poly([(.80 * math.cos(a - .10), .80 * math.sin(a - .10)), (.80 * math.cos(a + .10), .80 * math.sin(a + .10)), (.93 * math.cos(a), .93 * math.sin(a))], K)
        p.dot(0, .16, .25, K)
        p.dot(0, .16, .225, R)
        for k in range(16):
            a = math.radians(k * 22.5)
            p.poly([(.27 * math.cos(a - .10), .16 + .27 * math.sin(a - .10)), (.27 * math.cos(a + .10), .16 + .27 * math.sin(a + .10)), (.43 * math.cos(a), .16 + .43 * math.sin(a))], R)
        for x, y in ((-.42, -.42), (.42, -.42), (0, -.55)):
            p.dot(x, y, .10, K, .085)
            for q in range(4):
                p.dot(x - .09 + .06 * q, y + .125 - .012 * abs(q - 1.5), .025, K, .035)
                p.poly([(x - .10 + .06 * q, y + .15), (x - .08 + .06 * q, y + .15), (x - .09 + .06 * q, y + .20)], K)
        for s in (-1, 1):
            p.poly([(s * .55, .42), (s * .72, .34), (s * .55, .26)], B)
    else:                                                       # kiowa / generic: quartered with stars and a buffalo
        p.fan(0, 1.2, 90, 270, G)
        p.line([(0, -1), (0, 1)], .035, K)
        for x, y in ((.45, .55), (.62, .25), (.35, .05), (.55, -.2)):
            for k in range(4):
                p.poly(leaf(x, y, k * math.pi / 2, .09, .022), R)
        b = [(-.70, -.05), (-.66, .12), (-.52, .22), (-.38, .20), (-.20, .08), (-.12, .04), (-.10, -.12), (-.14, -.32), (-.19, -.32), (-.20, -.16), (-.42, -.18), (-.44, -.34), (-.50, -.34), (-.52, -.16), (-.64, -.20)]
        p.poly(b, K)
        p.line([(-.68, .10), (-.76, .19), (-.70, .23)], .02, K)
        p.ring(.92, 1.2, Y)
        p.ring(.90, .92, K)
    p.worn(.55, dict(lakota=7, comanche=9).get(kind, 11), H, 5)
    p.save("bl_" + kind)


def hausa():
    """cut and stitched leather: interlaced frames and squares"""
    p = Pic((112, 44, 24))
    K, C, G = (36, 24, 20), (206, 172, 112), (62, 82, 52)

    def frame(r, w, c):
        P = [(-r, -r), (r, -r), (r, r), (-r, r), (-r, -r)]
        p.line(P, w, c)
        p.dot(r, r, w * .5, c)
    for r, w, c in ((.93, .10, K), (.93, .012, C), (.82, .018, C), (.79, .012, K)):
        frame(r, w, c)
    for i in range(-3, 4):
        for j in range(-3, 4):
            x, y = i * .22, j * .22
            if (i + j) % 2 == 0:
                p.poly([(x - .10, y), (x, y - .10), (x + .10, y), (x, y + .10)], K)
                p.poly([(x - .055, y), (x, y - .055), (x + .055, y), (x, y + .055)], G if (i * j) % 2 else C)
            else:
                p.line([(x - .06, y - .06), (x + .06, y + .06)], .014, C)
                p.line([(x - .06, y + .06), (x + .06, y - .06)], .014, C)
    p.worn(.35, 6, (120, 70, 44))
    p.save("bl_hausa")


def crest():
    """the royal arms on the oval shield of the leather-coated frontier horse"""
    p = Pic((176, 140, 92))
    K, R, W, Y, B = (40, 28, 24), (142, 34, 30), (222, 210, 184), (196, 148, 52), (52, 66, 104)
    p.ring(.93, 1.2, K)
    p.ring(.89, .92, R)
    o = [(-.42, .40), (.42, .40), (.42, -.12), (.30, -.36), (0, -.52), (-.30, -.36), (-.42, -.12)]
    p.poly([(x * 1.10, y * 1.10) for x, y in o], Y)
    p.poly(o, W)
    p.poly([(-.42, .40), (0, .40), (0, -.04), (-.42, -.04)], R)
    p.poly([(0, -.04), (.42, -.04), (.42, -.12), (.30, -.36), (0, -.52)], R)
    for x, y in ((-.21, .18), (.20, -.24)):                      # castles
        p.poly([(x - .12, y - .13), (x + .12, y - .13), (x + .12, y + .04), (x + .04, y + .04), (x + .04, y + .13), (x - .04, y + .13), (x - .04, y + .04), (x - .12, y + .04)], Y)
        p.poly([(x - .025, y - .13), (x + .025, y - .13), (x + .025, y - .04), (x - .025, y - .04)], K)
    for x, y in ((.21, .18), (-.20, -.22)):                      # lions
        p.poly([(x - .11, y - .12), (x - .04, y - .02), (x - .10, y + .06), (x - .02, y + .13), (x + .08, y + .12), (x + .05, y + .02), (x + .12, y - .04), (x + .05, y - .13), (x, y - .05)], (110, 40, 74))
    p.poly([(-.36, .50), (-.40, .72), (-.22, .60), (-.12, .78), (0, .62), (.12, .78), (.22, .60), (.40, .72), (.36, .50)], Y)
    for s in (-1, 1):
        p.line([(s * .62, -.45), (s * .62, .55)], .07, W)
        p.line([(s * .52, .60), (s * .72, .60)], .05, Y)
        t = np.linspace(0, 1, 40)
        p.line([(s * (.62 + .085 * math.sin(9 * u)), -.40 + .9 * u) for u in t], .028, R)
    p.worn(.6, 12, (150, 112, 70))
    p.save("bl_crest")


def fret():
    """stepped fret of a Mexica feather shield"""
    p = Pic((42, 104, 74))
    Y, R, K = (214, 164, 48), (150, 36, 30), (30, 24, 24)
    p.ring(.90, 1.2, R)
    p.ring(.86, .90, Y)
    for s in (1, -1):
        q = [(-.80, .10), (-.62, .10), (-.62, .24), (-.44, .24), (-.44, .38), (-.26, .38), (-.26, .52), (.30, .52), (.30, .12), (-.02, .12), (-.02, .30), (.14, .30), (.14, .40), (-.14, .40), (-.14, .0), (.42, .0), (.42, .62), (-.44, .62), (-.80, .30)]
        p.poly([(s * x, s * y) for x, y in q], Y)
    p.worn(.2, 13, (90, 80, 60))
    p.save("bl_fret")


def woven(p, rings, step, polar=True, seed=0):
    """turns a drawing into coloured windings: one colour per piece of cane. polar: coils round the middle, otherwise plaited rows"""
    a = np.asarray(p.im)
    n = p.s
    y, x = np.mgrid[0:n, 0:n]
    x, y = (x + .5) / n * 2 - 1, 1 - (y + .5) / n * 2
    g = np.random.default_rng(seed)
    if polar:
        r, t = np.hypot(x, y), np.arctan2(y, x)
        k = np.floor(r * rings)
        rm = (k + .5) / rings
        w = step / np.maximum(rm, .05)
        q = np.floor(t / w + (k % 2) * .5)
        tm = (q + .5 - (k % 2) * .5) * w
        u, v = rm * np.cos(tm), rm * np.sin(tm)
        f, e = r * rings - k, t / w + (k % 2) * .5 - q
    else:
        k = np.floor((y + 1) * rings / 2)
        q = np.floor(x / step + (k % 2) * .5)
        u, v = (q + .5 - (k % 2) * .5) * step, (k + .5) * 2 / rings - 1
        f, e = (y + 1) * rings / 2 - k, x / step + (k % 2) * .5 - q
    i = np.clip(((1 - v) * .5 * n).astype(int), 0, n - 1), np.clip(((u + 1) * .5 * n).astype(int), 0, n - 1)
    c = a[i].astype(float)
    tone = g.random(4096)[((k * 131 + q * 37).astype(int)) % 4096]
    sh = (.62 + .38 * np.sin(np.pi * np.clip(f, 0, 1)) ** .6) * (.80 + .20 * np.sin(np.pi * np.clip(e, 0, 1)) ** .5) * (.88 + .24 * tone)
    p.im = Image.fromarray(np.clip(c * sh[..., None], 0, 255).astype(np.uint8))


def kalkan():
    """Ottoman cane shield wound with coloured silk"""
    R, C, B, G, Y, K = (142, 26, 30), (226, 210, 176), (36, 62, 104), (54, 98, 66), (206, 156, 62), (30, 22, 22)
    p = Pic(R)
    p.ring(.94, 1.2, B)
    for k in range(48):
        a = k * 7.5
        p.fan(.86, .94, a, a + 3.75, C, 6)
        p.fan(.86, .94, a + 3.75, a + 7.5, G, 6)
    p.ring(.845, .865, Y)
    for k in range(8):                                           # carnations on a red ground
        a = math.radians(k * 45)
        f = lambda r, w: (r * math.cos(a) - w * math.sin(a), r * math.sin(a) + w * math.cos(a))
        p.line([f(.36, 0), f(.62, 0)], .030, G)
        for s in (-1, 1):
            p.poly([f(.42, 0), f(.50, s * .10), f(.62, s * .13), f(.54, s * .04)], G)
        t = np.linspace(-1, 1, 13)
        p.poly([f(.58, 0)] + [f(.70 + .11 * (1 - abs(u)) + (.035 if i % 2 else 0), u * .19) for i, u in enumerate(t)], C)
        p.poly([f(.60, 0)] + [f(.685 + .06 * (1 - abs(u)), u * .105) for u in t], B)
        p.dot(*f(.64, 0), .022, Y)
        b = math.radians(k * 45 + 22.5)
        g = lambda r, w: (r * math.cos(b) - w * math.sin(b), r * math.sin(b) + w * math.cos(b))
        p.poly([g(.80, 0), g(.72, .055), g(.60, 0), g(.72, -.055)], Y)
        p.poly([g(.775, 0), g(.72, .03), g(.645, 0), g(.72, -.03)], B)
        p.dot(*g(.49, 0), .036, C)
        p.dot(*g(.49, 0), .018, R)
    p.ring(.335, .365, Y)
    for k in range(24):
        p.fan(.27, .335, k * 15, k * 15 + 7.5, C, 6)
        p.fan(.27, .335, k * 15 + 7.5, k * 15 + 15, K, 6)
    p.ring(0, .27, B)
    woven(p, 36, .022, True, 4)
    p.worn(.22, 21, (160, 130, 96), 5)
    p.save("bl_kalkan")


def sipar():
    """Persian steel shield: chiselled panels, gold lines and arabesques"""
    D, M, L, A = (86, 82, 78), (118, 114, 108), (150, 146, 138), (212, 164, 74)
    p = Pic(D)

    def panel(r0, r1, a0, a1, c, e):
        """cartouche with rounded ends between two circles"""
        t = np.linspace(0, 1, 40)
        q = np.clip(np.minimum(t, 1 - t) / e, 0, 1) ** .45
        m, h = (r0 + r1) / 2, (r1 - r0) / 2
        a = np.radians(a0 + (a1 - a0) * t)
        P = [((m + h * w) * math.cos(b), (m + h * w) * math.sin(b)) for b, w in zip(a, q)] + [((m - h * w) * math.cos(b), (m - h * w) * math.sin(b)) for b, w in zip(a[::-1], q[::-1])]
        p.poly(P, c)

    def vine(r0, r1, a0, a1, n, c, w=.010):
        m, h = (r0 + r1) / 2, (r1 - r0) / 2
        t = np.linspace(0, 1, 200)
        a = np.radians(a0 + (a1 - a0) * t)
        rr = m + h * .55 * np.sin(n * np.pi * t)
        p.line(list(zip(rr * np.cos(a), rr * np.sin(a))), w, c)
        for k in range(1, 2 * n):
            u = k / (2 * n)
            b = math.radians(a0 + (a1 - a0) * u)
            sg = 1 if math.sin(n * math.pi * u + .01) > 0 else -1
            q = m + h * .55 * math.sin(n * math.pi * u)
            for d in (-.7, 0, .7):
                p.poly(leaf(q * math.cos(b), q * math.sin(b), b + (math.pi if sg > 0 else 0) + d, h * .62, h * .15), c)
            p.dot(q * math.cos(b), q * math.sin(b), h * .13, c)
    for r0, r1 in ((.975, 1.02), (.80, .815), (.945, .955), (.40, .412), (.205, .217)):
        p.ring(r0, r1, A)
    p.ring(.815, .945, (58, 54, 52))
    for k in range(8):
        panel(.828, .932, k * 45 + 3, k * 45 + 42, A, .10)
        panel(.836, .924, k * 45 + 4, k * 45 + 41, (52, 49, 47), .10)
        vine(.84, .92, k * 45 + 7, k * 45 + 38, 5, A, .008)
        p.dot(.88 * math.cos(math.radians(k * 45 + .1)), .88 * math.sin(math.radians(k * 45 + .1)), .030, A)
    for k in range(12):                                          # twelve lobes with vines between them
        a = math.radians(k * 30)
        t = np.linspace(-1, 1, 30)
        lobe = [(.42 + .35 * (1 - abs(u) ** 2.4) ** .55, 13.4 * u) for u in t]
        P = [(r * math.cos(a + math.radians(w)), r * math.sin(a + math.radians(w))) for r, w in lobe]
        p.poly(P, M)
        p.line(P, .012, A)
        for q, sz in ((.50, .075), (.585, .095), (.675, .075)):
            for d in (-1.05, -.45, .45, 1.05):
                p.poly(leaf(q * math.cos(a), q * math.sin(a), a + d, sz, sz * .20), L)
            p.dot(q * math.cos(a), q * math.sin(a), .013, A)
        p.line([(.44 * math.cos(a), .44 * math.sin(a)), (.735 * math.cos(a), .735 * math.sin(a))], .010, L)
        b = a + math.radians(15)
        rose_at(p, .735 * math.cos(b), .735 * math.sin(b), .042, A)
    for k in range(24):
        a = math.radians(k * 15)
        p.poly([(.395 * math.cos(a), .395 * math.sin(a)), (.225 * math.cos(a + .12), .225 * math.sin(a + .12)), (.225 * math.cos(a - .12), .225 * math.sin(a - .12))], M if k % 2 else L)
    rose_at(p, 0, 0, .17, A, 12)
    p.worn(.28, 15, (70, 60, 52))
    p.save("bl_sipar")


def congo():
    """plaited shield of the Congo basin: black lozenges on natural cane"""
    p = Pic((176, 138, 82))
    K, N = (30, 23, 19), (120, 78, 42)
    for y in (-.92, .92):
        p.poly([(-1, y - .05), (1, y - .05), (1, y + .05), (-1, y + .05)], K)
    for j in range(-2, 3):
        y = j * .36
        for i in range(-2, 3):
            x = i * .5
            p.poly([(x - .22, y), (x, y + .16), (x + .22, y), (x, y - .16)], K)
            p.poly([(x - .12, y), (x, y + .088), (x + .12, y), (x, y - .088)], (190, 152, 96))
            p.poly([(x - .05, y), (x, y + .04), (x + .05, y), (x, y - .04)], N)
        for s in (-1, 1):
            p.line([(-1 + .25 * k, y + .18 + (.03 if k % 2 else -.03)) for k in range(9)], .028, K)
    woven(p, 74, .055, False, 6)
    p.worn(.25, 23, (110, 80, 48), 5)
    p.save("bl_congo")


def maasai():
    """painted buffalo hide of the Maasai: red, white and black fields along a middle band"""
    p = Pic((214, 200, 168))
    R, K, W = (150, 48, 30), (32, 26, 24), (222, 212, 186)
    t = np.linspace(-1, 1, 60)
    p.poly([(-1, -1), (0, -1), (0, 1), (-1, 1)], R)
    p.poly([(-.10, 1), (.10, 1), (.10, -1), (-.10, -1)], W)
    p.line([(-.115, 1), (-.115, -1)], .035, K)
    p.line([(.115, 1), (.115, -1)], .035, K)
    for k in range(18):
        y = -.94 + k * .11
        p.poly([(-.07, y), (.07, y + .02), (.07, y + .07), (-.07, y + .05)], K)
    for s in (-1, 1):
        for q, c in ((.46, K), (.38, W if s < 0 else R), (.27, K), (.20, W)):
            p.poly([(s * (.13 + q * math.sqrt(max(0, 1 - u * u))), u * .52) for u in t] + [(s * .13, .52), (s * .13, -.52)], c)
        for u in np.linspace(-.8, .8, 15):
            x = math.sqrt(max(0, 1 - u * u)) * .90
            p.dot(s * x, u * .96, .028, K)
    p.worn(.5, 31, (150, 116, 82))
    p.save("bl_maasai")


ALL = dict(scroll=scroll, band=band, chip=chip, koru=koru, tiger=tiger, mughal=mughal, lakota=lambda: plains("lakota"), comanche=lambda: plains("comanche"), kiowa=lambda: plains("kiowa"), hausa=hausa, crest=crest, fret=fret, pierce=pierce, kalkan=kalkan, sipar=sipar, congo=congo, maasai=maasai)
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n]()
