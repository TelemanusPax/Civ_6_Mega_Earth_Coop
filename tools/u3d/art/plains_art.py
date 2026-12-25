"""Draws the pictures for kit/wear_plains.py: Chilkat blanket and tunic, crests for button blankets and armour, ghost shirts, painted robes. Run with the system Python: python plains_art.py [name ...]
Sizes in cm, origin below in the middle, y up. Shirts (name ends in _front): the shirt seen flat, 130 x 95 cm, its lower edge 60 cm above the floor. Robes: 120 x 115 cm, the upper edge is the neck."""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
S = 3
BLACK, RED, WHITE, YELLOW, GREEN, BLUE, NAVY = "#1b1714", "#a3231f", "#e9e1cb", "#d2a236", "#5f9a92", "#2c4f86", "#1a2340"


class Sheet:
    def __init__(self, w, h, px=8, bg=None):
        self.w, self.h, self.px, self.k = w, h, px, px * S
        self.im = Image.new("RGBA", (int(w * self.k), int(h * self.k)), bg or (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
        self.lines = []

    def P(self, pts):
        return [((x + self.w / 2) * self.k, (self.h - y) * self.k) for x, y in pts]

    def poly(self, pts, c):
        self.d.polygon(self.P(pts), fill=c)
        return pts

    def both(self, pts, c):
        self.poly(pts, c)
        self.poly([(-x, y) for x, y in pts], c)

    def line(self, pts, w, c, closed=False):
        q = self.P(list(pts) + ([pts[0]] if closed else []))
        r = w * self.k / 2
        self.d.line(q, fill=c, width=max(1, int(w * self.k)), joint="curve")
        for x, y in q:
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=c)

    def save(self, name):
        im = self.im.resize((int(self.w * self.px), int(self.h * self.px)), Image.LANCZOS)
        im.save(os.path.join(HERE, "plains_%s.png" % name))
        print(name, im.size)


def turn(pts, deg, c=(0, 0)):
    a = math.radians(deg)
    return [(c[0] + (x - c[0]) * math.cos(a) - (y - c[1]) * math.sin(a), c[1] + (x - c[0]) * math.sin(a) + (y - c[1]) * math.cos(a)) for x, y in pts]


def ovoid(cx, cy, w, h, deg=0, k=.62, dent=.12):
    """the bean-like oval of the north-west coast: full above, flat or dented below"""
    t = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    f = lambda v: np.sign(v) * np.abs(v) ** k
    x, y = w / 2 * f(np.cos(t)), h / 2 * f(np.sin(t))
    y = np.where(y < 0, y + dent * h * np.cos(np.pi * x / w) * (-y / (h / 2)), y)
    return turn(list(zip(cx + x, cy + y)), deg, (cx, cy))


def uform(cx, cy, w, h, th, deg=0, tip=.12):
    """U-form, closed above, legs running out in points below"""
    t = np.linspace(np.pi, 0, 30)
    f = lambda v: np.sign(v) * np.abs(v) ** .62
    top = min(h * .55, w * .62)
    out = [(-w / 2, -h / 2)] + [(w / 2 * f(math.cos(a)), h / 2 - top + top * f(math.sin(a))) for a in t] + [(w / 2, -h / 2)]
    a, b = w / 2 - th * .72, top - th
    inn = [(w / 2 - th * tip, -h / 2)] + [(a * f(math.cos(q)), h / 2 - top + b * f(math.sin(q))) for q in t[::-1]] + [(-w / 2 + th * tip, -h / 2)]
    return turn([(cx + x, cy + y) for x, y in out + inn], deg, (cx, cy))


def eye(s, cx, cy, w, h, deg=0, line=BLACK, white=WHITE, fill=None, th=.13):
    s.poly(ovoid(cx, cy, w, h, deg), line)
    s.poly(ovoid(cx, cy, w * (1 - 2 * th), h * (1 - 2.4 * th), deg), fill or white)
    lid = [(cx + x * w * .39, cy + y * h * .27) for x, y in ((-1, -.1), (-.5, .75), (0, 1), (.5, .75), (1, -.1), (.5, -.8), (0, -1), (-.5, -.8))]
    if fill:
        s.poly(turn(lid, deg, (cx, cy)), white)
    s.poly(ovoid(cx, cy, w * .36, h * .44, deg, .85, .04), line)


def splitu(s, cx, cy, w, h, deg=0, line=BLACK, fill=GREEN, inner=WHITE, th=1.6):
    """U-form with a coloured, split middle"""
    s.poly(uform(cx, cy, w, h, th, deg), line)
    a = [(-.5, -.5), (-.5, .1), (-.36, .36), (0, .45), (.36, .36), (.5, .1), (.5, -.5), (.12, -.5), (.04, .12), (0, .2), (-.04, .12), (-.12, -.5)]
    s.poly(turn([(cx + x * (w - 2.9 * th), cy + y * (h - 2.3 * th) - th * .2) for x, y in a], deg, (cx, cy)), fill)


def rr(x0, y0, x1, y1, r):
    r = min(r, abs(x1 - x0) / 2, abs(y1 - y0) / 2)
    out = []
    for cx, cy, a in ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)):
        out += [(cx + r * math.cos(math.radians(a + b)), cy + r * math.sin(math.radians(a + b))) for b in range(0, 91, 15)]
    return out


def cell(s, kind, x0, y0, x1, y1, line=BLACK, a=GREEN, b=YELLOW, white=WHITE, th=1.5):
    """one field of a Chilkat weaving, drawn left and right"""
    for m in (1, -1) if x0 > .01 else (1,):                       # a field that starts in the middle spans both sides
        X0, X1 = sorted((x0 * m, x1 * m)) if x0 > .01 else (-x1, x1)
        cx, cy, w, h = (X0 + X1) / 2, (y0 + y1) / 2, X1 - X0, y1 - y0
        s.poly(rr(X0 + .25, y0 + .25, X1 - .25, y1 - .25, min(w, h) * .32), line)
        inner = rr(X0 + th, y0 + th, X1 - th, y1 - th, min(w, h) * .24)
        s.poly(inner, white if kind in "EeFTu" else b if kind in "YS" else a)
        if kind == "E":
            s.poly(rr(X0 + th * 1.5, y0 + th * 1.5, X1 - th * 1.5, y1 - th * 1.5, min(w, h) * .2), b)
            eye(s, cx, cy, w - th * 4.0, h - th * 4.0, 0, line, white, None, .12)
        elif kind == "e":
            eye(s, cx, cy, w - th * 3.2, h - th * 3.2, 0, line, white, a, .11)
        elif kind == "U":
            s.poly(uform(cx, cy - th * .4, w - th * 3.4, h - th * 3.0, th * 1.1), line)
            s.poly([(cx - .1 * w, y0 + th), (cx, cy + h * .12), (cx + .1 * w, y0 + th)], white)
        elif kind == "u":
            splitu(s, cx, cy, w - th * 3, h - th * 3, 180, line, b, white, th * .8)
        elif kind == "Y":
            s.poly(uform(cx, cy + th * .4, w - th * 3.4, h - th * 3.0, th * 1.1, 180), line)
        elif kind == "S":
            n = max(2, int(h / 3.2))
            for i in range(n):
                y = y0 + th + (h - 2 * th) * (i + .5) / n
                s.poly(rr(X0 + th * 1.4, y - .55, X1 - th * 1.4, y + .55, .5), line)
        elif kind == "T":
            n = max(4, int(w / 3.2))
            for i in range(1, n):
                x = X0 + th + (w - 2 * th) * i / n
                s.poly([(x - .4, y0 + th), (x + .4, y0 + th), (x + .4, y1 - th), (x - .4, y1 - th)], line)
            s.poly([(X0 + th, cy - .5), (X1 - th, cy - .5), (X1 - th, cy + .5), (X0 + th, cy + .5)], line)
        elif kind == "F":
            for q in (1, -1):
                eye(s, cx + q * w * .22, cy + h * .14, w * .34, h * .36, 0, line, white, a, .13)
            s.poly(rr(cx - w * .28, y0 + h * .14, cx + w * .28, y0 + h * .34, h * .08), line)
            s.poly(rr(cx - w * .23, y0 + h * .19, cx + w * .23, y0 + h * .29, h * .05), RED if line == NAVY else white)
            s.poly([(cx - w * .05, cy + h * .02), (cx + w * .05, cy + h * .02), (cx + w * .08, cy - h * .12), (cx - w * .08, cy - h * .12)], line)


def field(s, rows, x0, x1, y1, scale=1.0, **kw):
    """rows = [(height, [(kind, share of the width), ...]), ...] from top to bottom, right half (mirrored)"""
    y = y1
    for h, cells in rows:
        x, t = x0, sum(c[1] for c in cells)
        for k, w in cells:
            q = (x1 - x0) * w / t
            cell(s, k, x, y - h * scale, x + q, y, **kw)
            x += q
        y -= h * scale


def chilkat():
    W, H, V = 120, 115, 26                                       # V: how much lower the middle hangs
    s = Sheet(W, H, 9)
    low = lambda x: V * abs(x) / (W / 2)
    shape = lambda d: [(-W / 2 + d, H - d), (W / 2 - d, H - d), (W / 2 - d, low(W / 2) + d * 1.1), (0, d * 1.2), (-W / 2 + d, low(W / 2) + d * 1.1)]
    s.poly(shape(-3), BLACK), s.poly(shape(4.2), YELLOW), s.poly(shape(7.6), BLACK), s.poly(shape(8.8), WHITE)
    top = H - 9.6
    s.poly([(-38.2, 14), (38.2, 14), (38.2, top + .8), (-38.2, top + .8)], BLACK), s.poly([(-37, 14), (37, 14), (37, top), (-37, top)], WHITE)
    field(s, [(13, [("Y", 5), ("U", 7), ("E", 10), ("S", 5)]), (18, [("u", 6), ("E", 15), ("U", 6)]), (10, [("T", 14), ("Y", 8), ("e", 9)]), (17, [("e", 13), ("U", 7), ("Y", 7)]), (9, [("T", 18), ("S", 8), ("U", 6)])], 0, 37, top)
    field(s, [(16, [("E", 1)]), (12, [("U", 1), ("Y", 1)]), (15, [("e", 1)]), (12, [("Y", 1), ("u", 1)]), (12, [("E", 1)])], 38.6, 51, top)
    for m in (1, -1):                                            # the big eyes of the head in the point of the V
        eye(s, m * 13, 29, 19, 12, 0, BLACK, WHITE, GREEN, .11)
        s.poly(uform(m * 29.5, 30.5, 10, 11, 1.6), BLACK)
        s.poly(uform(m * 29.5, 29.0, 5, 6, 1.4), GREEN)
    s.poly([(-9, 21), (9, 21), (0, 13)], BLACK), s.poly([(-5.5, 19.6), (5.5, 19.6), (0, 15)], YELLOW)
    s.save("chilkat")


def tunic():
    s = Sheet(130, 95, 8, WHITE)
    Z0 = 60
    for y in (66, 70, 74):                                       # stripes at the hem
        s.poly([(-65, y - Z0), (65, y - Z0), (65, y - Z0 + 2.0), (-65, y - Z0 + 2.0)], BLACK if y != 70 else YELLOW)
    s.poly([(-25, 79 - Z0), (25, 79 - Z0), (25, 139 - Z0), (-25, 139 - Z0)], BLACK), s.poly([(-23.4, 80.6 - Z0), (23.4, 80.6 - Z0), (23.4, 137.6 - Z0), (-23.4, 137.6 - Z0)], YELLOW)
    s.poly([(-22, 82 - Z0), (22, 82 - Z0), (22, 136.4 - Z0), (-22, 136.4 - Z0)], WHITE)
    field(s, [(9, [("U", 5), ("E", 9), ("S", 4)]), (14, [("e", 14), ("U", 6)]), (7, [("T", 14), ("Y", 6)]), (13, [("F", 12), ("U", 5)]), (10.5, [("Y", 4), ("E", 9), ("u", 5)])], 0, 22, 136.2 - Z0, th=1.2)
    for m in (1, -1):                                            # sleeves: bands
        for i, x in enumerate(np.arange(36, 66, 4.0)):
            c = (BLACK, YELLOW, BLACK, GREEN)[i % 4]
            q = [(x, 146 - Z0 - (x - 30)), (x + 2.0, 144 - Z0 - (x - 30)), (x - 10, 132 - Z0 - (x - 30)), (x - 12, 134 - Z0 - (x - 30))]
            s.poly([(m * a, b) for a, b in q], c)
    s.save("tunic_front")


def eagle(s, cx, cy, k, line=RED, ground=None, eyec=WHITE, inner=NAVY, rec=False):
    """crest: bird seen from the front with spread wings, head turned to its right. k: half span in cm"""
    q = k / 40
    T = lambda pts: [(cx + x * q, cy + y * q) for x, y in pts]
    out = []

    def add(pts, c=line, r=False):
        s.poly(T(pts), c)
        if r:
            out.append(T(pts))
    for m in (1, -1):
        M = lambda pts: [(m * x, y) for x, y in pts]
        add(M([(6, 14), (13, 24), (24, 28), (34, 25), (39.5, 16), (40, 4), (36, -4), (30, 3), (22, 8), (13, 8), (8, 4)]), r=True)
        add(M(ovoid(22, 17.5, 15, 10.5, -14)), inner)
        add(M(ovoid(22, 17.5, 12.2, 8, -14)), line)
        add(M(ovoid(22, 17.5, 9.2, 5.2, -14)), eyec)
        add(M(ovoid(22, 17.6, 4.2, 3.4, -14, .85)), inner)
        for i, (x, y, l) in enumerate(((36.5, -9, 21), (29.5, -11.5, 25), (22.5, -11, 26), (15.6, -8.5, 23))):
            add(M(uform(x, y, 6.6, l, 1.9, 180)), r=True)
            add(M(uform(x, y + 2.4, 2.7, l * .52, 1.2, 180)), inner if i % 2 else line)
        add(M([(5, -14), (12, -15), (15, -23), (11, -21), (10.5, -27), (7.5, -22), (4, -25), (4.5, -18)]), r=True)
    add(ovoid(0, -2, 19, 25), r=True)
    add(ovoid(0, -1.6, 15, 20.5), inner)
    for m in (1, -1):
        add([(m * x, y) for x, y in ovoid(3.9, 1.5, 6.6, 5.4)], eyec)
        add([(m * x, y) for x, y in ovoid(3.9, 1.6, 3.2, 3.0, 0, .85)], inner)
    add([(-5, -5), (5, -5), (4, -8), (-4, -8)], line)
    for x in (-7, 0, 7):
        add(uform(x, -26, 7, 18, 1.9, 180 + x * .9), r=True)
        add(uform(x, -24, 2.8, 9, 1.2, 180 + x * .9), inner)
    add([(-9.5, 10), (-7.4, 25), (-1, 32.4), (8.5, 33.4), (17, 29), (20.6, 20), (15, 11), (6, 8.6)], inner)
    add([(-7, 12), (-5, 24), (0, 30), (8, 31), (15, 27), (18, 20), (14.5, 14), (13.5, 19), (9, 20), (7, 15), (6, 11)], r=True)
    add(ovoid(5.4, 24.4, 8.4, 6.0), eyec)
    add(ovoid(5.6, 24.4, 4.0, 3.4, 0, .85), inner)
    return out


def whale(s, cx, cy, k, line=RED, inner=NAVY, eyec=WHITE):
    """crest: killer whale in profile"""
    q = k / 40
    T = lambda pts: [(cx + x * q, cy + y * q) for x, y in pts]
    out = []

    def add(pts, c=line, r=False):
        s.poly(T(pts), c)
        if r:
            out.append(T(pts))
    add([(-38, -6), (-36, 6), (-28, 13), (-14, 16), (4, 13), (18, 5), (26, -4), (31, -5), (36, 4), (40, 14), (40.5, 4), (37, -6), (41, -18), (34, -17), (27, -12), (16, -10), (0, -13), (-18, -17), (-32, -15)], r=True)
    add([(-10, 15), (-8, 27), (-2, 38), (6, 42), (3, 33), (5, 22), (8, 12)], r=True)
    add(ovoid(-.5, 25, 7, 9, 20), inner), add(ovoid(-.5, 25, 3.6, 5, 20), eyec)
    add(ovoid(-24, 1.5, 17, 12), inner), add(ovoid(-24, 1.5, 13.6, 8.8), eyec), add(ovoid(-24, 1.6, 6.4, 5.4, 0, .85), inner)
    add([(-37, -7), (-14, -10.6), (-14, -13.4), (-34, -12)], inner)
    for i in range(6):
        add([(-34 + i * 3.4, -8.0 - i * .4), (-31.4 + i * 3.4, -8.3 - i * .4), (-31.6 + i * 3.4, -11.2 - i * .3), (-33.8 + i * 3.4, -11.0 - i * .3)], eyec)
    for x, y, w, h, a in ((-6, 0, 8, 13, 200), (4, -1, 7, 12, 205), (13, -2, 6, 9, 212)):
        add(uform(x, y, w, h, 1.7, a), inner)
    add([(-14, -14), (-10, -25), (0, -31), (8, -28), (2, -22), (0, -12)], r=True)
    add(uform(-3, -21, 5, 8, 1.4, 200), inner)
    return out


def resample(P, d):
    P = np.array(P + [P[0]], float)
    l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    at = np.linspace(0, l[-1], max(4, int(l[-1] / d)), endpoint=False)
    return np.stack([np.interp(at, l, P[:, i]) for i in (0, 1)], 1)


def crests():
    """robes: crest in the middle; <name>.json: places for buttons along its outline (cm: right of the middle, down from the top)"""
    for name, fn, cy, k in (("eagle", eagle, 58, 36), ("whale", whale, 58, 38)):
        s = Sheet(120, 115, 8)
        out = fn(s, 0, cy, k)
        pts = []
        for o in out:
            o = np.array(o)
            c = o.mean(0)
            for p in resample(o.tolist(), 2.1):
                p = p + (p - c) / max(np.linalg.norm(p - c), 1e-6) * .5
                if all(np.hypot(*(p - q)) > 1.7 for q in pts):
                    pts.append(p)
        s.save("crest_" + name)
        json.dump([[round(float(x), 2), round(float(115 - y), 2)] for x, y in pts], open(os.path.join(HERE, "plains_crest_%s.json" % name), "w"))
        print(len(pts), "buttons")
    s = Sheet(130, 95, 8)                                        # painted on hide armour and tunics: black formlines with red
    eagle(s, 0, 46, 23, BLACK, None, "#c9b48c", RED)
    s.save("crest_front")


def band():
    """painted front of twined slat armour, 70 x 22 cm"""
    s = Sheet(70, 22, 14, "#c4ab7c")
    s.poly([(-35, 0), (35, 0), (35, 1.2), (-35, 1.2)], BLACK), s.poly([(-35, 20.8), (35, 20.8), (35, 22), (-35, 22)], BLACK)
    kw = dict(white="#c4ab7c", a=GREEN, b=RED, th=1.1)
    field(s, [(19.4, [("e", 13), ("U", 7), ("E", 13)])], 0, 34.6, 20.7, **kw)
    s.save("band")


def star(cx, cy, r, n=5, a0=90, r2=.42):
    return [(cx + (r if i % 2 == 0 else r * r2) * math.cos(math.radians(a0 + i * 180 / n)), cy + (r if i % 2 == 0 else r * r2) * math.sin(math.radians(a0 + i * 180 / n))) for i in range(2 * n)]


BIRD = [(0, 10), (1.6, 9.5), (2.6, 7.6), (1.8, 6), (2.6, 4.6), (6, 6.8), (11, 6.2), (15.5, 2.5), (17, -3), (14.6, -1), (14.4, -5), (12, -2), (11.4, -6), (9, -2.6), (8, -6), (5.6, -2.4), (3.2, -3), (3.0, -7), (5.4, -12), (3.0, -11.2), (1.6, -13), (0, -11.4)]


def bird(s, cx, cy, k, c, c2=None, deg=0):
    P = [(x * k / 17, y * k / 17) for x, y in BIRD]
    P = P + [(-x, y) for x, y in P[::-1]]
    s.poly(turn([(cx + x, cy + y) for x, y in P], deg, (cx, cy)), c)
    if c2:
        for m in (1, -1):
            for j in range(4):
                s.line(turn([(cx + m * (4 + j * 2.8) * k / 17, cy + (3.6 - j * .5) * k / 17), (cx + m * (5.2 + j * 3) * k / 17, cy + (-1.4 - j * .4) * k / 17)], deg, (cx, cy)), k * .035, c2)
        s.poly(star(cx, cy + 1.0 * k / 17, k * .10, 4, 90, .35), c2)


def turtle(s, cx, cy, k, c, c2):
    s.poly(ovoid(cx, cy, k * 1.25, k * 1.55, 0, .95, 0), c)
    for x, y in ((.62, .62), (.66, -.55)):
        for m in (1, -1):
            s.poly(ovoid(cx + m * x * k, cy + y * k, k * .5, k * .26, m * (35 if y > 0 else -35), .9, 0), c)
    s.poly(ovoid(cx, cy + k * .98, k * .36, k * .46, 0, .9, 0), c)
    for i in range(5):
        s.poly(ovoid(cx, cy + k * (.5 - i * .25), k * .13, k * .13, 0, 1, 0), c2)


def ghosts():
    rng = np.random.default_rng(4)
    Z0 = 60
    blue, red, wh, br = "#3d5f8c", "#a5281f", "#ece6d6", "#4a2f1e"
    for name, back in (("ghost_front", 0), ("ghost_back", 1)):  # Arapaho and Lakota hide shirt: blue neck with stars, eagles, turtle
        s = Sheet(130, 95, 8)
        d = 26 if not back else 20
        neck = [(-19, 146 - Z0), (19, 146 - Z0), (0, 142 - d - Z0)]
        s.poly([(-21.6, 147 - Z0), (21.6, 147 - Z0), (0, 142 - d - 4.6 - Z0)], red), s.poly(neck, blue)
        for x, y, r in ((0, 122, 2.2), (-5.5, 129, 2.1), (5.5, 129, 2.1), (0, 134, 2.2), (-10, 136, 2.0), (10, 136, 2.0)):
            s.poly(star(x, y - Z0, r), wh)
        for m in (1, -1):
            bird(s, m * 27, 128 - Z0, 7.5, red, None, m * -8), bird(s, m * 14.5, 102 - Z0, 9.5, br, "#d2a236")
            for x, y in ((22, 112), (32, 116), (38, 126), (42, 118), (40, 108), (47, 112), (50, 103), (45, 100), (9, 88), (21, 90), (17, 78), (6, 114)):
                s.poly(star(m * x, y - Z0, 2.1), wh)
        turtle(s, 0, 90 - Z0, 6.2, red, wh)
        s.save(name)
    for name, back in (("ghostcloth_front", 0), ("ghostcloth_back", 1)):   # Lakota muslin: blue yoke, great eagle, moon, stars, hail, dragonflies
        s = Sheet(130, 95, 8)
        s.poly([(-65, 95), (65, 95), (65, 60), (24, 70), (0, 142 - 20 - Z0), (-24, 70), (-65, 60)], blue)
        s.line([(-65, 60), (-24, 70), (0, 142 - 20 - Z0), (24, 70), (65, 60)], 1.6, red)
        for i in range(46):
            x, y = rng.uniform(-62, 62), rng.uniform(66, 86)
            s.poly(star(x, y, rng.uniform(1.0, 1.9), 4 if i % 3 else 5), wh)
        if back:
            bird(s, 0, 100 - Z0, 20, "#201a18", "#d8c9a0")
        else:
            bird(s, 0, 98 - Z0, 17, "#201a18", "#a5281f")
            s.poly(ovoid(0, 116 - Z0, 7, 7, 0, 1, 0), "#d2a236"), s.poly(ovoid(1.8, 117 - Z0, 6.0, 6.0, 0, 1, 0), blue)
        for m in (1, -1):
            x, y = m * 20, 84 - Z0
            s.line([(x, y + 6), (x, y - 5)], .8, "#2a6a4a"), s.line([(x - 4, y + 3.4), (x + 4, y + 3.4)], .8, "#2a6a4a"), s.line([(x - 3.4, y + 1), (x + 3.4, y + 1)], .7, "#2a6a4a")
            for i in range(14):
                s.poly(ovoid(m * rng.uniform(4, 27), rng.uniform(74, 112) - Z0, 1.5, 1.5, 0, 1, 0), red if i % 2 else blue)
        s.save(name)


def robes():
    s = Sheet(120, 115, 8)                                       # the feathered circle
    cx, cy = 0, 62
    s.poly(ovoid(cx, cy, 11, 11, 0, 1, 0), BLACK), s.poly(ovoid(cx, cy, 6, 6, 0, 1, 0), "#d2a236")
    for ring, (r, l, n, w) in enumerate(((8, 9, 18, 2.1), (17, 10, 30, 2.3), (27, 12, 42, 2.7))):
        for i in range(n):
            a = 360 / n * (i + ring * .5)
            q = [(0, 0), (w * .55, l * .45), (w * .5, l * .8), (0, l), (-w * .5, l * .8), (-w * .55, l * .45)]
            c = (BLACK, "#9c2a20", BLACK, "#c8962e")[i % 4] if ring else (BLACK, "#9c2a20")[i % 2]
            s.poly(turn([(cx + x, cy + r + y) for x, y in q], a, (cx, cy)), c)
            s.poly(turn([(cx + x * .35, cy + r + 1.5 + y * .55) for x, y in q], a, (cx, cy)), "#e8dcc0")
    for x in range(-58, 60, 10):
        s.poly([(x, 6), (x + 5, 15), (x + 10, 6)], "#9c2a20" if (x // 10) % 2 else BLACK)
    s.line([(-60, 5), (60, 5)], 1.2, BLACK), s.line([(-60, 16.5), (60, 16.5)], 1.2, "#2c4f86")
    s.save("robe_sun")
    s = Sheet(120, 115, 8)                                       # deeds in war: riders and men on foot
    rng = np.random.default_rng(8)
    horse = [(-9, 1), (-7, 4), (-2, 4.4), (3, 4.2), (6, 6.5), (8, 9.6), (9.2, 9.2), (12.4, 6.4), (11.6, 5.2), (9, 6), (7.6, 2), (10.5, -1), (13.5, -4.5), (12.2, -5), (8, -1.8), (5.6, -.4), (5, -4), (6.6, -7.6), (5.0, -7.6), (3.2, -3.4), (2.4, -.6), (-3, -.8), (-5.4, -3.6), (-9.4, -5.8), (-9.8, -4.8), (-6.6, -2), (-7.2, .4), (-11, -2.4), (-12, .5), (-10, 2.4)]
    for i in range(17):
        x, y = -46 + (i % 5) * 23 + rng.uniform(-4, 4), 98 - (i // 5) * 22 + rng.uniform(-3, 3)
        c, m, k = (BLACK, "#9c2a20", "#c8962e", "#2c4f86", "#6b4a30")[(i * 3 + 1) % 5], 1 if i % 3 else -1, .82
        T = lambda pts: [(x + m * a * k, y + b * k) for a, b in pts]
        if i % 4 != 3:
            s.poly(T(horse), c)
        man, y1 = ("#5a3a26", 9.5) if i % 4 != 3 else (c, 5)
        s.line(T([(0, y1 - 7), (0, y1)]), 2.2 * k, man), s.line(T([(0, y1 - 1.5), (4.5, y1 - 2.6)]), 1.0 * k, man), s.line(T([(-1.2, y1 - 7), (1.6, y1 - 12.5)]), 1.2 * k, man)
        s.poly(T([(a, b + y1 + 2.4) for a, b in ovoid(0, 0, 3.4, 3.6, 0, 1, 0)]), man)
        for j in range(3):
            s.line(T([(-1, y1 + 3.6), (-4.4 - j, y1 + 6.6 - j * 1.6)]), .8 * k, BLACK if j % 2 else "#9c2a20")
        s.line(T([(5, y1 - 7), (4, y1 + 9)]), .55 * k, BLACK)
        if i % 2:
            s.poly(T([(a, b) for a, b in ovoid(3.4, y1 - 3.4, 5.4, 5.4, 0, 1, 0)]), ("#c8962e", "#2c4f86")[i % 4 == 1]), s.poly(T([(a, b) for a, b in ovoid(3.4, y1 - 3.4, 2.4, 2.4, 0, 1, 0)]), "#9c2a20")
    s.save("robe_deeds")
    s = Sheet(120, 115, 8)                                       # box and border
    for d, c in ((3, BLACK), (4.4, None), (7, "#9c2a20"), (8.2, None)):
        s.line([(-60 + d, 3 + d), (60 - d, 3 + d), (60 - d, 112 - d), (-60 + d, 112 - d)], 1.0, c, True) if c else None
    for x in range(-52, 50, 9):
        for y in (13, 102):
            s.poly([(x, y - 3), (x + 4.5, y + 3), (x + 9, y - 3)], BLACK if (x // 9) % 2 else "#c8962e")
    s.poly([(-32, 34), (32, 34), (32, 82), (-32, 82)], BLACK), s.poly([(-30, 36), (30, 36), (30, 80), (-30, 80)], "#d9c49a")
    for i in range(5):
        for m in (1, -1):
            s.poly([(m * (3 + i * 5.4), 38), (m * (7.4 + i * 5.4), 58), (m * (3 + i * 5.4), 78), (m * (1.2 + i * 5.4), 58)], ("#9c2a20", BLACK, "#2c4f86", "#c8962e", BLACK)[i])
    s.save("robe_box")


if __name__ == "__main__":
    todo = dict(chilkat=chilkat, tunic=tunic, crests=crests, band=band, ghosts=ghosts, robes=robes)
    for n in sys.argv[1:] or todo:
        todo[n]()
