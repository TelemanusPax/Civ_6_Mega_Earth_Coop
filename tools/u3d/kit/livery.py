"""Paint shop for machines. Two things:
1. Flat drawings made by code (Art): insignia, letters, numbers, nose art. An Art is 1 high; u runs to the right, v up, the origin is its centre.
2. Sheet: a sheet of skin measured in metres on which camouflage, panel lines, rivets, markings, stains and chips are painted; it becomes the textures of a surface.
Needs numpy only; Blender is used at the very end (Sheet.material). Colours are screen colours ("#rrggbb")."""
import math
import numpy as np
F4 = np.float32


def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        c = "".join(x * 2 for x in c) if len(c) == 3 else c
        c = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return np.array(c[:3], F4)


# ================================================================ shapes: fn(u, v) -> distance to the edge, negative inside
def disc(r=.5, c=(0, 0), ry=None):
    if ry is None:
        return lambda u, v: np.hypot(u - c[0], v - c[1]) - r
    return lambda u, v: (np.hypot((u - c[0]) / r, (v - c[1]) / ry) - 1) * min(r, ry)


def rect(w, h, c=(0, 0), round=0.0, turn=0.0):
    ca, sa = math.cos(math.radians(turn)), math.sin(math.radians(turn))

    def fn(u, v):
        x, y = u - c[0], v - c[1]
        x, y = np.abs(x * ca + y * sa) - w / 2 + round, np.abs(y * ca - x * sa) - h / 2 + round
        return np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0) - round
    return fn


def curve(pts, n=10, closed=True):
    """smooth line through points (Catmull-Rom)"""
    p = np.asarray(pts, float)
    q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q[:-3], q[1:-2], q[2:-1], q[3:])]
    return np.concatenate(out + ([] if closed else [p[-1:]]))


def poly(pts, smooth=0):
    """closed outline; smooth = steps per side of a soft curve through the points"""
    p = curve(pts, smooth) if smooth else np.asarray(pts, float)

    def fn(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        d, ins = np.full(u.shape, 1e9), np.zeros(u.shape, bool)
        for a, b in zip(p, np.roll(p, -1, 0)):
            e = b - a
            wu, wv = u - a[0], v - a[1]
            t = np.clip((wu * e[0] + wv * e[1]) / max(e @ e, 1e-12), 0, 1)
            d = np.minimum(d, (wu - e[0] * t) ** 2 + (wv - e[1] * t) ** 2)
            c = (a[1] > v) != (b[1] > v)
            if c.any():
                ins ^= c & (u < a[0] + (v - a[1]) * e[0] / (e[1] if e[1] else 1e-12))
        return np.sqrt(d) * np.where(ins, -1, 1)
    return fn


def stroke(pts, w, closed=False, smooth=0, square=False):
    """line of width w through points"""
    p = curve(pts, smooth, closed) if smooth else np.asarray(pts, float)
    if closed:
        p = np.concatenate([p, p[:1]])

    def fn(u, v):
        d = np.full(np.broadcast(u, v).shape, 1e9)
        for a, b in zip(p[:-1], p[1:]):
            d = np.minimum(d, seg(u, v, a, b, w / 2, *((w / 2, w / 2) if square else (None, None))))
        return d
    return fn


def seg(u, v, a, b, r, e0=None, e1=None):
    """one stroke; e0, e1: how far a square end reaches past the point, None = round end"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = math.hypot(*(b - a))
    e = (b - a) / L if L > 1e-6 else np.array([1.0, 0.0])
    x, y = (u - a[0]) * e[0] + (v - a[1]) * e[1], np.abs((v - a[1]) * e[0] - (u - a[0]) * e[1])
    lo, hi = -(e0 or 0), L + (e1 or 0)
    dx, dy = np.abs(x - (lo + hi) / 2) - (hi - lo) / 2, y - r
    d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
    if e0 is None:
        d = np.where(x < 0, np.hypot(x, y) - r, d)
    if e1 is None:
        d = np.where(x > L, np.hypot(x - L, y) - r, d)
    return d


def star(n=5, r=.5, inner=None, turn=0.0, c=(0, 0)):
    """inner: radius of the notches (None = the regular star whose edges line up)"""
    k = inner if inner is not None else r * (math.cos(2 * math.pi / n) / math.cos(math.pi / n) if n > 4 else .4)
    a = np.pi / 2 + math.radians(turn) + np.arange(2 * n) * np.pi / n
    q = np.where(np.arange(2 * n) % 2 == 0, r, k)
    return poly(np.stack([c[0] + np.cos(a) * q, c[1] + np.sin(a) * q], 1))


def cross(w=.25, l=1.0, turn=0.0):
    a, b = rect(l, w, turn=turn), rect(w, l, turn=turn)
    return lambda u, v: np.minimum(a(u, v), b(u, v))


def patee(l=1.0, w0=.16, w1=.42, bow=.05):
    """iron cross: arms widen from w0 at the centre to w1 at the ends"""
    h, s = l / 2, []
    t = np.linspace(0, 1, 7)
    side = np.stack([w0 / 2 + (h - w0 / 2) * t, w0 / 2 + (w1 - w0) / 2 * t ** 1.7], 1)
    arm = np.concatenate([side[:0], side, side[::-1] * (1, -1)])
    for k in range(4):
        c, d = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        s.append((side[::-1] * (1, -1)) @ np.array([[c, d], [-d, c]]))
        s.append(side @ np.array([[c, d], [-d, c]]))
    # walk round: lower side outwards, upper side inwards
    out = []
    for k in range(4):
        c, d = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        R = np.array([[c, d], [-d, c]])
        out += [(side * (1, -1)) @ R, side[::-1] @ R]
    return poly(np.concatenate(out))


def moon(r=.5, r2=.4, shift=.16):
    """crescent open to the right"""
    a, b = disc(r), disc(r2, (shift, 0))
    return lambda u, v: np.maximum(a(u, v), -b(u, v))


def grow(s, d):
    return lambda u, v: s(u, v) - d


def minus(a, b):
    return lambda u, v: np.maximum(a(u, v), -b(u, v))


def both_in(a, b):
    return lambda u, v: np.maximum(a(u, v), b(u, v))


def union(*s):
    def fn(u, v):
        d = s[0](u, v)
        for x in s[1:]:
            d = np.minimum(d, x(u, v))
        return d
    return fn


def moved(s, c=(0, 0), turn=0.0, scale=1.0, flip=False):
    ca, sa = math.cos(math.radians(turn)), math.sin(math.radians(turn))

    def fn(u, v):
        x, y = (u - c[0]) / scale, (v - c[1]) / scale
        x, y = x * ca + y * sa, y * ca - x * sa
        return s(-x if flip else x, y) * scale
    return fn


# ================================================================ Art
class Art:
    """layers of (colour, shape); colour None rubs out. w: width when the height is 1"""

    def __init__(self, *layers, w=1.0):
        self.layers, self.w = list(layers), w

    def __add__(self, o):
        a = Art(*self.layers, *o.layers, w=max(self.w, o.w))
        return a

    def put(self, c=(0, 0), scale=1.0, turn=0.0, flip=False):
        """the same drawing somewhere else inside a larger one"""
        a = Art(*[(k, moved(s, c, turn, scale, flip)) for k, s in self.layers])
        a.w = max(1.0, 2 * (abs(c[0]) + self.w * scale / 2))
        return a

    def draw(self, U, V, px):
        """colour (.., 3) and cover (..) at points; px = size of a dot in units of the drawing"""
        sh = np.broadcast(U, V).shape
        col, al = np.zeros(sh + (3,), F4), np.zeros(sh, F4)
        for c, s in self.layers:
            k = np.clip(.5 - s(U, V) / px, 0, 1).astype(F4)
            if c is None:
                al *= 1 - k
                continue
            col += (rgb(c) - col) * np.where(al + k > 0, k / np.maximum(al + k - al * k, 1e-6), 0)[..., None]
            al += (1 - al) * k
        return col, al

    def image(self, n=400, back="#808080"):
        """picture as an array, to look at"""
        w = int(n * self.w * 1.1)
        U, V = np.meshgrid((np.arange(w) + .5 - w / 2) / n * 1.1, (n / 2 - np.arange(n) - .5) / n * 1.1)
        c, a = self.draw(U, V, 1.1 / n)
        return c * a[..., None] + rgb(back) * (1 - a[..., None])


def rings(*spec):
    """roundel from outside to inside: rings('#1c2f5c', 1, '#d8d4c6', .64, '#9c2a26', .32); numbers are diameters"""
    return Art(*[(spec[i], disc(spec[i + 1] / 2)) for i in range(0, len(spec), 2)])


def stripes(*cols, vertical=True, w=1.0, parts=None):
    """bands side by side (fin flash, rudder stripes, flags); parts: their relative widths; colour None stays bare"""
    p = np.asarray(parts or [1] * len(cols), float)
    e = np.concatenate([[0], np.cumsum(p) / p.sum()])
    out = []
    for c, a, b in zip(cols, e[:-1], e[1:]):
        if c:
            out.append((c, rect((b - a) * w, 1, ((a + b) / 2 * w - w / 2, 0)) if vertical else rect(w, b - a, (0, .5 - (a + b) / 2))))
    return Art(*out, w=w)


# ---------------------------------------------------------------- letters: strokes in a box from 0 to 1; * = rounded corner, ~ = round end inside another stroke
GLYPHS = {
    "A": "0,0 .5,1 1,0;.17,.3~ .83,.3~", "B": "0,0 0,1 .95,1* .95,.53* 0,.53~;0,.53~ 1,.53* 1,0* 0,0", "C": "1,.76 1,1* 0,1* 0,0* 1,0* 1,.24", "D": "0,0 0,1 1,1* 1,0* 0,0",
    "E": "1,1 0,1 0,0 1,0;0,.52~ .82,.52", "F": "1,1 0,1 0,0;0,.5~ .82,.5", "G": "1,.76 1,1* 0,1* 0,0* 1,0* 1,.46 .52,.46", "H": "0,0 0,1;1,0 1,1;0,.5~ 1,.5~", "I": "0,0 0,1", "J": "1,1 1,0* 0,0* 0,.26",
    "K": "0,0 0,1;1,1 0,.38;.3,.58~ 1,0", "L": "0,1 0,0 1,0", "M": "0,0 0,1 .5,.3 1,1 1,0", "N": "0,0 0,1 1,0 1,1", "O": "0,.5 0,1* 1,1* 1,0* 0,0* 0,.5", "P": "0,0 0,1 1,1* 1,.44* 0,.44~", "Q": "0,.5 0,1* 1,1* 1,0* 0,0* 0,.5;.62,.3 1.04,-.06",
    "R": "0,0 0,1 1,1* 1,.46* 0,.46~;.5,.46~ 1,0", "S": "1,.78 1,1* 0,1* 0,.5* 1,.5* 1,0* 0,0* 0,.22", "T": "0,1 1,1;.5,1~ .5,0", "U": "0,1 0,0* 1,0* 1,1", "V": "0,1 .5,0 1,1", "W": "0,1 .25,0 .5,.8 .75,0 1,1", "X": "0,0 1,1;0,1 1,0",
    "Y": "0,1 .5,.46~;1,1 .5,.46~;.5,.46~ .5,0", "Z": "0,1 1,1 0,0 1,0", "0": "0,.5 0,1* 1,1* 1,0* 0,0* 0,.5", "1": "0,.8 1,1 1,0", "2": "0,.76 0,1* 1,1* 1,.56* 0,0 1,0", "3": "0,.79 0,1* .95,1* .95,.52* .4,.52~;.4,.52~ 1,.52* 1,0* 0,0* 0,.21",
    "4": ".74,0 .74,1 0,.28 1,.28", "5": ".95,1 .06,1 0,.58~;0,.58~ 1,.62* 1,0* 0,0* 0,.2", "6": ".96,.8 .96,1* 0,1* 0,0* 1,0* 1,.57* 0,.57~", "7": "0,1 1,1 .36,0", "8": ".06,.75 .06,1* .94,1* .94,.52* .06,.52* .06,.75;0,.26 0,.52* 1,.52* 1,0* 0,0* 0,.26",
    "9": ".04,.2 .04,0* 1,0* 1,1* 0,1* 0,.43* 1,.43~", "-": "0,.5 1,.5", ".": ".5,0 .5,0", "/": "0,0 1,1", "!": ".5,1 .5,.3;.5,0 .5,0", "&": "1,.1 .1,.85* .5,1.05* .8,.75* 0,.3* .2,0* .7,0* 1,.45",
    "\u0660": ".5,.45 .5,.55", "\u0661": ".5,0 .5,1", "\u0662": ".2,0 .2,1 .3,.72* .9,.72* .9,1", "\u0663": ".15,0 .15,1 .2,.75* .5,.75* .5,1 .55,.75* .95,.75* .95,1", "\u0664": ".9,1 .2,.8* .2,.52* .7,.5 .15,.45* .15,0* .9,.05",
    "\u0665": "0,.4 .1,.85* .5,1* .95,.7* .95,.1* .5,.05* .05,.1* 0,.4", "\u0666": ".1,1 .85,1 .85,0", "\u0667": "0,1 .5,0 1,1", "\u0668": "0,0 .5,1 1,0", "\u0669": ".85,.6 .15,.55* .15,1* .85,1* .85,0"}
NARROW = {"I": 0, "1": .34, ".": 0, "-": .6, "!": 0, "M": 1.25, "W": 1.45, "\u0661": 0, "\u0660": .2}


def glyph(ch, w, s, soft=.5, cut=False):
    """strokes of one letter on a box w wide and 1 high, stroke width s: list of (a, b, lengthening at a, at b; None = round end) and of corner pieces (outline).
    soft: radius of round corners against the box width; cut: straight cut corners (American block letters)"""
    k = NARROW.get(ch, 1)
    w = max(s, (w - s) * k + s)
    out = []
    for run in GLYPHS[ch].split(";"):
        q = [(x.rstrip("*~"), x[-1]) for x in run.split()]
        R = np.array([[float(x) for x in p.split(",")] for p, _ in q])
        P = R * (w - s, 1 - s) + s / 2
        n = len(P)
        rn = [m == "*" for _, m in q]
        pts, kind = [P[0]], [None if q[0][1] == "~" else "end"]
        for i in range(1, n - 1):
            if not rn[i]:
                pts.append(P[i])
                kind.append("corner")
                continue
            a, b = P[i - 1] - P[i], P[i + 1] - P[i]
            la, lb = math.hypot(*a), math.hypot(*b)
            r = min(soft * (w - s) if not cut else .28 * (w - s), la * (.5 if rn[i - 1] else 1), lb * (.5 if rn[i + 1] else 1))
            u, v = P[i] + a / la * r, P[i] + b / lb * r
            t = np.linspace(0, 1, 2 if cut else 9)[:, None]
            for c in u + (v - u) * t if cut else (1 - t) ** 2 * u + 2 * t * (1 - t) * (P[i] * .82 + (u + v) / 2 * .18) + t * t * v:
                if math.hypot(*(c - pts[-1])) > 1e-6:
                    pts.append(c)
                    kind.append("cut" if cut else None)
        if math.hypot(*(P[-1] - pts[-1])) > 1e-6 or len(pts) == 1:
            pts.append(P[-1])
            kind.append(None)
        kind[-1] = None if q[-1][1] == "~" else "end"
        if n > 2 and (R[0] == R[-1]).all():
            kind[0] = kind[-1] = None                           # closed ring
        pts = np.array(pts)
        ends = []
        for i, inner in ((0, 1), (len(pts) - 1, len(pts) - 2)):  # a stroke that runs out of the box is cut off by its edge
            d, e = pts[i] - pts[inner], R[0 if i == 0 else -1]
            d = d / max(math.hypot(*d), 1e-9)
            far = any((e[j] <= 0 and d[j] < -.5) or (e[j] >= 1 and d[j] > .5) for j in (0, 1))
            ends.append(s * (1.3 if far else .5))
        for i in range(len(pts) - 1):
            e = [ends[0 if j == 0 else 1] if kind[j] == "end" else None if kind[j] is None else s * .12 for j in (i, i + 1)]
            out.append((pts[i], pts[i + 1], e[0], e[1]))
        for i in range(1, len(pts) - 1):
            if kind[i] in ("corner", "cut"):
                a, b = pts[i] - pts[i - 1], pts[i + 1] - pts[i]
                a, b = a / math.hypot(*a), b / math.hypot(*b)
                t = np.sign(a[0] * b[1] - a[1] * b[0]) or 1.0
                na, nb = np.array([a[1], -a[0]]) * t * s / 2, np.array([b[1], -b[0]]) * t * s / 2
                m = na + nb
                m = m / max(m @ m, 1e-9) * s * s / 2
                L = math.hypot(*m)
                m = m * min(1, s * 2.2 / L)
                out.append(np.array([pts[i], pts[i] + na, pts[i] + m, pts[i] + nb]))
    return out, w


def letters(txt, stroke=.17, width=.62, gap=.15, soft=.5, cut=False, slant=0.0, stencil=0.0):
    """shape of a word, 1 high; returns (shape, width)"""
    G, x = [], 0.0
    for ch in txt.upper():
        if ch == " ":
            x += width * .7 + gap
            continue
        g, w = glyph(ch, width, stroke, soft, cut)
        G.append((g, x, w))
        x += w + gap
    W = x - gap

    def fn(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float) + W / 2 - np.asarray(v, float) * math.tan(math.radians(slant)), np.asarray(v, float) + .5)
        d = np.full(u.shape, 9.0)
        for g, x0, w in G:
            m = (u > x0 - .25) & (u < x0 + w + .25)
            if not m.any():
                continue
            q, y = u[m] - x0, v[m]
            e = np.full(q.shape, 9.0)
            for x in g:
                e = np.minimum(e, poly(x)(q, y) if isinstance(x, np.ndarray) else seg(q, y, x[0], x[1], stroke / 2, x[2], x[3]))
            e = np.maximum(e, np.maximum(np.maximum(-q, q - w), np.maximum(-y, y - 1)))
            if stencil:
                e = np.maximum(e, stencil / 2 - np.abs(q - w / 2))
            d[m] = np.minimum(d[m], e)
        return d
    return fn, W


def text(txt, color="#c9c9bd", edge=None, ew=.05, shadow=None, **kw):
    """word or number as Art. edge: colour of an outline ew wide; shadow: colour of a drop shadow; other options: see letters()"""
    s, w = letters(txt, **kw)
    lay = [(color, s)]
    if edge:
        lay = [(edge, grow(s, ew))] + lay
    if shadow:
        lay = [(shadow, moved(grow(s, ew if edge else 0), (.05, -.05)))] + lay
    return Art(*lay, w=w + 2 * ew)


# ---------------------------------------------------------------- national markings (drawn 1 high or 1 in diameter)
BLUE, RED, WHITE, YELLOW, BLACK = "#23304f", "#93322c", "#d3d0c4", "#c9a13a", "#1b1b1c"


def star_disc(blue="#22304c", white=WHITE, red=None):
    return Art((blue, disc(.5)), (white, star(5, .5)), *([(red, disc(.155))] if red else []))


def us_bars(red=None, blue="#22304c", white=WHITE):
    """American star with bars of 1943 (red: with the red stripe of 1947)"""
    b = .0625
    lay = [(blue, union(disc(.5 + b), rect(2 + 2 * b, .25 + 2 * b, (0, .125)))), (white, rect(2, .25, (0, .125)))]
    if red:
        lay.append((red, rect(2, .0833, (0, .125))))
    lay += [(blue, disc(.5)), (white, star(5, .5))]
    return Art(*[(c, moved(s, scale=1 / 1.125)) for c, s in lay], w=2.125 / 1.125)


def balken(core=.25, edge=.0625, black=BLACK, white=WHITE, thin=.02, l=1.0):
    """German bar cross: black core, white angles along the arms, thin black rim (thin=0 for 1918)"""
    c = cross(core, l)
    w = cross(core + 2 * edge, l)
    k = cross(core + 2 * edge + 2 * thin, l)
    return Art(*([(black, k)] if thin else []), (white, w), (black, c))


def iron(black=BLACK, white=WHITE, edge=.05, field=None):
    """iron cross of 1914-1918 with white rim; field: colour of a square ground"""
    s = patee(1 - 2 * edge, .17, .46)
    return Art(*([(field, rect(1, 1))] if field else []), (white, grow(s, edge)), (black, s))


def soviet(red="#a32a22", rim=WHITE, rim2=None, w=.045):
    lay = [(red, star(5, .5 - (w * 2 if rim else 0) - (w if rim2 else 0)))]
    if rim:
        lay = [(rim, star(5, .5 - (w if rim2 else 0)))] + lay
    if rim2:
        lay = [(rim2, star(5, .5))] + lay
    return Art(*lay)


def vpaf(red="#b5281f", gold="#dcae3a"):
    """North Vietnam: gold star on a red disc, red bars, gold rims"""
    b = .035
    k = 1 / (1 + 2 * b)
    lay = [(gold, union(disc(.5 + b), rect(2.0 + 2 * b, .36 + 2 * b))), (red, rect(2.0, .36)), (gold, disc(.5 + b)), (red, disc(.5)), (gold, star(5, .40))]
    return Art(*[(c, moved(s, scale=k)) for c, s in lay], w=2.07 * k)


def roc(blue="#27407c", white="#dcdcd4"):
    """sun with twelve rays of the Republic of China"""
    return Art((blue, disc(.5)), (white, star(12, .455, .27, 15)), (blue, disc(.265)), (white, disc(.235)))


INSIGNIA = dict(
    raf_ww1=lambda: rings(WHITE, 1, "#26365c", .93, WHITE, .62, "#9c302a", .31),                          # with the thin white rim of dark machines
    raf_a=lambda: rings(BLUE, 1, WHITE, .6, RED, .2), raf_a1=lambda: rings(YELLOW, 1, BLUE, .714, WHITE, .43, RED, .143),
    raf_b=lambda: rings(BLUE, 1, RED, .4), raf_c=lambda: rings(BLUE, 1, WHITE, .5, RED, .375), raf_c1=lambda: rings(YELLOW, 1, BLUE, .889, WHITE, .444, RED, .333),
    raf_flash=lambda: stripes(RED, WHITE, BLUE, parts=(11, 2, 11)), raf_flash40=lambda: stripes(RED, WHITE, BLUE), raf_post=lambda: rings("#1d3f8a", 1, "#e4e2da", .667, "#b3251f", .333),
    saaf=lambda: rings(YELLOW, 1, BLUE, .889, WHITE, .444, "#c06a28", .333), saaf_post=lambda: rings("#c8752c", 1, "#e2e0d8", .8, "#27407c", .6),
    seac=lambda: rings(BLUE, 1, "#7d98b5", .42), rnzaf=lambda: Art(*[(c, moved(s, scale=1)) for c, s in [(BLUE, rect(2.1, .30)), (WHITE, rect(2.02, .22)), (BLUE, disc(.5)), (WHITE, disc(.22))]], w=2.1),
    us=us_bars, us_1947=lambda: us_bars("#a83030"), us_1942=lambda: star_disc(), us_1919=lambda: star_disc(red="#a63328"),
    france_ww1=lambda: rings("#a5342c", 1, "#dcd8cc", .667, "#2c4578", .333), france=lambda: rings(YELLOW, 1, "#a5342c", .92, "#d8d4c8", .62, "#2c4578", .31),
    france_tail=lambda: stripes("#2c4578", "#d8d4c8", "#a5342c"), belgium=lambda: rings("#a5302a", 1, "#d6b13c", .667, BLACK, .333),
    german=balken, german_1918=lambda: balken(.2, .06, thin=0), german_ww1=iron, german_ww1_field=lambda: iron(field=WHITE, edge=.03), hungary=lambda: Art((BLACK, rect(1, 1)), (WHITE, cross(.2, .82))),
    austria_ww1=lambda: iron(edge=.0), ottoman=lambda: Art((WHITE, rect(1, 1)), (BLACK, rect(.84, .84))), turkey=lambda: Art(("#dcd8cc", rect(1, 1)), ("#b02a26", rect(.82, .82))),
    turkey_tail=lambda: Art(("#b02a26", rect(1, 1)), ("#e4e0d6", moved(moon(.3, .24, .075), (-.08, 0))), ("#e4e0d6", star(5, .125, turn=90, c=(.2, 0)))),
    soviet=soviet, soviet_plain=lambda: soviet(rim=None), soviet_kremlin=lambda: soviet(rim=WHITE, rim2="#a32a22", w=.03), soviet_yellow=lambda: soviet(rim=YELLOW, w=.03),
    japan=lambda: Art(("#a5281f", disc(.5))), japan_rim=lambda: rings(WHITE, 1, "#a5281f", .86), vietnam=vpaf, china=roc,
    spain=lambda: rings("#a5302a", 1, "#d6b13c", .667, "#a5302a", .333), spain_disc=lambda: Art((BLACK, disc(.5))), spain_x=lambda: Art((BLACK, cross(.16, 1.3, 45))),
    italy_ww1=lambda: rings("#a5302a", 1, "#dcd8cc", .667, "#3c6b41", .333), india=lambda: rings("#2f6b3c", 1, "#e2dfd4", .667, "#d2812f", .333), iran=lambda: rings("#a5302a", 1, "#e2dfd4", .667, "#3a7a4a", .333),
    ethiopia=lambda: rings("#3a7a42", 1, "#d8b23a", .667, "#a5302a", .333), nigeria=lambda: rings("#2f7a48", 1, "#e2dfd4", .667, "#2f7a48", .333), ghana=lambda: rings("#a5302a", 1, "#d8b23a", .667, "#2f6b3c", .333) + Art((BLACK, star(5, .15))),
    bangladesh=lambda: rings("#2f6b3c", 1, "#a5302a", .6), peru=lambda: rings("#a5302a", 1, "#e2dfd4", .667, "#a5302a", .333), venezuela=lambda: rings("#d8b23a", 1, "#27407c", .667, "#a5302a", .333),
    mexico=lambda: Art(*[(c, moved(star(3, r, r / 2), (0, -.08), 180)) for c, r in (("#a5302a", .6), ("#e2dfd4", .4), ("#2f6b3c", .2))]), chile=lambda: Art(("#27407c", disc(.5)), ("#e2dfd4", star(5, .42))),
    brazil=lambda: Art(("#2f6b3c", star(5, .5)), *[("#d8b23a", moved(poly([(0, 0), (0, .5), (-.1123, .1545)]), turn=72 * k)) for k in range(5)], ("#e2dfd4", disc(.175)), ("#27407c", disc(.145))), indonesia=lambda: stripes("#a5302a", "#e2dfd4", vertical=False),
    afghan=lambda: rings(BLACK, 1, "#a5302a", .7, "#2f6b3c", .4), siam=lambda: rings("#a5302a", 1, "#e2dfd4", .84, "#27407c", .68, "#e2dfd4", .36, "#a5302a", .2))


def insignia(name, **kw):
    if name not in INSIGNIA:
        raise KeyError("no insignia '%s'; known: %s" % (name, " ".join(sorted(INSIGNIA))))
    return INSIGNIA[name](**kw)


def bombs(n=24, color="#c9a13a", per=12, w=.42):
    """rows of small bombs, the tally of missions; 1 high in all"""
    rows = (n + per - 1) // per
    k = 1 / rows
    b = Art((color, union(disc(.17 * k, ry=.30 * k), rect(.07 * k, .26 * k, (0, .30 * k)), rect(.24 * k, .12 * k, (0, .38 * k)))))
    out = []
    for i in range(n):
        out += b.put(((i % per - (per - 1) / 2) * w * k, .5 - (i // per + .5) * k)).layers
    return Art(*out, w=per * w * k)


def shark(teeth=7, red="#8e2a24", white="#d9d5c8", black="#1a1a1a", tongue=True):
    """shark mouth, nose to the left; 1 high, about 1.9 wide"""
    up = curve([(-.95, .10), (-.55, .24), (0, .30), (.55, .36), (.95, .50)], 10, False)
    lo = curve([(.95, .50), (.60, .02), (.1, -.36), (-.45, -.46), (-.95, -.30)], 10, False)
    m = np.concatenate([up, lo])
    lay = [(black, grow(poly(m), .035)), (red, poly(m))]
    for line, sgn in ((up, -1), (lo[::-1], 1)):
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        for i in range(teeth):
            a, b, c = (np.array([np.interp(x / teeth * s[-1], s, line[:, k]) for k in (0, 1)]) for x in (i + .04, i + .96, i + .5))
            h = .26 * (1 - .45 * abs(i / (teeth - 1) - .4))
            lay.append((white, both_in(poly(np.array([a, c + (.0, sgn * h), b, c - (0, sgn * .1)])), poly(m))))
    if tongue:
        lay.insert(2, ("#b8574c", both_in(poly([(-.2, -.4), (.0, -.14), (.35, .02), (.55, .0), (.2, -.36)], 8), poly(m))))
    return Art(*lay, w=1.95)


def eye(white="#d9d5c8", black="#1a1a1a", iris="#8e2a24"):
    return Art((black, disc(.5, ry=.36)), (white, disc(.44, ry=.30)), (iris, disc(.2, (-.08, 0))), (black, disc(.12, (-.08, 0))))


# ================================================================ camouflage: pattern(p, q) in metres -> positive inside the colour
_T = np.random.default_rng(7).random((256, 256)).astype(F4)


def waves(p, q, size, seed=0, oct=2):
    """smooth random field of blotch size `size`, about -1 .. 1; the same place always gives the same value"""
    out, a, tot = 0, 1.0, 0
    for k in range(oct):
        x, y = p / size * 2 ** k + seed * 17.3 + k * 5.1, q / size * 2 ** k + seed * 9.7 + k * 3.3
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - i, y - j
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        t = lambda a_, b_: _T[(i + a_) & 255, (j + b_) & 255]
        out = out + a * ((t(0, 0) * (1 - fx) + t(1, 0) * fx) * (1 - fy) + (t(0, 1) * (1 - fx) + t(1, 1) * fx) * fy - .5) * 2
        tot += a
        a *= .5
    return out / tot * 1.6


def bands(width=1.2, angle=55, wave=.45, seed=0, shift=0.0, share=.5):
    """broad wavy bands (British, Soviet, Italian schemes). width of a pair of bands in metres; angle to the wing; share of this colour"""
    c, s = math.sin(math.radians(angle)), math.cos(math.radians(angle))

    def fn(p, q):
        w = waves(p, q, width * 1.1, seed) * wave
        return (np.sin(((p * c + q * s) / width + w + shift) * 2 * np.pi) - math.cos(math.pi * share)) * width / 6.283
    return fn


def blotches(size=1.2, share=.5, seed=0, stretch=(1, 1)):
    return lambda p, q: (waves(p / stretch[0], q / stretch[1], size, seed) - (1 - 2 * share) * .62) * size * .35


def mottle(size=.35, share=.35, seed=0):
    """small soft spots (use with a soft edge)"""
    return lambda p, q: (waves(p, q, size, seed, 1) - (1 - 2 * share) * .8) * size * .3


def areas(*outlines, smooth=8):
    """exact pattern: closed outlines [(p, q), ...] in metres, p = x of the plane, q = metres to the left of the centre line (over the skin of the body)"""
    P = [poly(o, smooth) for o in outlines]
    B = [(np.min(o, 0) - 1, np.max(o, 0) + 1) for o in map(np.asarray, outlines)]

    def fn(p, q):
        d = np.full(np.broadcast(p, q).shape, 9.0)
        p, q = np.broadcast_arrays(p, q)
        for f, (lo, hi) in zip(P, B):
            m = (p > lo[0]) & (p < hi[0]) & (q > lo[1]) & (q < hi[1])
            if m.any():
                d[m] = np.minimum(d[m], f(p[m], q[m]))
        return -d
    return fn


def splinter(size=1.6, seed=0, share=.5):
    """straight-edged German pattern"""
    r = np.random.default_rng(seed)
    a = r.uniform(0, np.pi, 5)
    off = r.uniform(0, 1, 5)

    def fn(p, q):
        s = 0
        near = 9.0
        for k in range(3):
            x = ((p * np.cos(a[k]) + q * np.sin(a[k])) / size + off[k]) * (.8 + .3 * k)
            f = x - np.floor(x)
            s = s + np.floor(x).astype(int) * (k + 1)
            near = np.minimum(near, np.minimum(f, 1 - f) * size)
        return np.where((s * 7 + seed) % 10 < share * 10, near, -near)
    fn.fine = True
    return fn


def cells(colors, size=.4, kind="hex", turn=0.0, seed=0, edge=None, repeat=(5, 3)):
    """printed fabric of many colours: kind hex (Austria-Hungary, naval) or lozenge (German four- and five-colour). Gives colours, not a field"""
    C = np.stack([rgb(c) for c in colors])
    ca, sa = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    sq = (1.0, 1.0) if kind == "hex" else (1.35, .8)
    order = np.random.default_rng(seed).permutation(repeat[0] * repeat[1]) % len(C)

    def fn(p, q):
        x, y = (p * ca + q * sa) / size / sq[0], (q * ca - p * sa) / size / sq[1]
        h = math.sqrt(3) / 2
        best, own, second = 9.0, 0, 9.0
        r0 = np.floor(y / h)
        for dr in (0, 1):
            r = r0 + dr
            o = np.where(r % 2 == 0, 0.0, .5)
            c = np.round(x - o) + o
            for dc in (0,):
                d = np.hypot(x - c, y - r * h)
                k = (np.floor(c).astype(int) % repeat[0]) + (r.astype(int) % repeat[1]) * repeat[0]
                own = np.where(d < best, k, own)
                second = np.minimum(second, np.maximum(d, best))
                best = np.minimum(best, d)
        col = C[order[own]]
        if edge:
            col = np.where((second - best < .05)[..., None], rgb(edge), col)
        return col.astype(F4)
    fn.colors = True
    return fn


# ================================================================ Sheet: a painted sheet of skin in metres
def lerp_up(g, h, w):
    """enlarges a small array smoothly to h x w (edge to edge)"""
    r, c = g.shape[:2]
    y, x = np.linspace(0, r - 1, h), np.linspace(0, c - 1, w)
    i, j = np.minimum(y.astype(int), r - 2), np.minimum(x.astype(int), c - 2)
    fy, fx = (y - i).astype(F4), (x - j).astype(F4)
    e = (slice(None),) + (None,) * (g.ndim - 1)
    a = g[i] * (1 - fy)[e] + g[i + 1] * fy[e]
    e = (None, slice(None)) + (None,) * (g.ndim - 2)
    return a[:, j] * (1 - fx)[e] + a[:, j + 1] * fx[e]


class Sheet:
    """a = metres along, b = metres across. col: screen colour, rough, metal, hi: relief in millimetres. plan(a, b) -> (p, q) for camouflage"""

    def __init__(self, name, a, b, res=.003, seed=0, plan=None):
        self.name, self.res, self.seed = name, res, seed
        self.a0, self.b0 = a[0], b[0]
        self.w, self.h = max(8, int(math.ceil((a[1] - a[0]) / res))), max(8, int(math.ceil((b[1] - b[0]) / res)))
        self.a1, self.b1 = a[0] + self.w * res, b[0] + self.h * res
        self.plan = plan or (lambda A, B: (A, B))
        sh = (self.h, self.w)
        self.col, self.rough, self.metal, self.hi = np.full(sh + (3,), .5, F4), np.full(sh, .6, F4), np.zeros(sh, F4), np.zeros(sh, F4)
        self.wash = np.zeros(sh, F4)                            # dark in the joints
        self.rng = np.random.default_rng(seed + 1)
        self.todo = {}                                          # joints and rivets waiting for flush()

    # ---- places
    def uv(self, a, b):
        return np.stack([(np.asarray(a) - self.a0) / (self.a1 - self.a0), (np.asarray(b) - self.b0) / (self.b1 - self.b0)], -1)

    def axes(self, win=None):
        A = (self.a0 + (np.arange(self.w) + .5) * self.res).astype(F4)
        B = (self.b0 + (np.arange(self.h) + .5) * self.res).astype(F4)
        return (A[None], B[:, None]) if win is None else (A[win[1]][None], B[win[0]][:, None])

    def win(self, a0, a1, b0, b1):
        """the part of the sheet between these metres (None when outside)"""
        i0, i1 = max(0, int((min(a0, a1) - self.a0) / self.res)), min(self.w, int((max(a0, a1) - self.a0) / self.res) + 2)
        j0, j1 = max(0, int((min(b0, b1) - self.b0) / self.res)), min(self.h, int((max(b0, b1) - self.b0) / self.res) + 2)
        return (slice(j0, j1), slice(i0, i1)) if i1 > i0 and j1 > j0 else None

    def field(self, fn, step=6):
        """a smooth function of (A, B) worked out on a coarse net and enlarged"""
        r, c = self.h // step + 2, self.w // step + 2
        A, B = np.linspace(self.a0, self.a1, c), np.linspace(self.b0, self.b1, r)
        return lerp_up(np.asarray(fn(A[None], B[:, None]) * np.ones((r, c)), F4), self.h, self.w)

    def noise(self, da, db, seed=0, oct=1):
        """random field 0..1 with spots da x db metres"""
        rg = np.random.default_rng(self.seed * 101 + seed)
        out, tot, k = 0, 0, 1.0
        for _ in range(oct):
            r, c = max(2, int((self.b1 - self.b0) / db) + 2), max(2, int((self.a1 - self.a0) / da) + 2)
            r, c = min(r, self.h), min(c, self.w)
            out = out + k * lerp_up(rg.random((r, c)).astype(F4), self.h, self.w)
            tot += k
            k, da, db = k * .55, da / 2.1, db / 2.1
        return out / tot

    # ---- paint
    def fill(self, color, rough=.6, metal=0.0, mask=1.0, win=None):
        w = win or (slice(None), slice(None))
        m = np.asarray(mask, F4)
        c = rgb(color) if not isinstance(color, np.ndarray) or color.ndim == 1 else color
        if np.ndim(mask) == 0 and mask == 1:
            self.col[w], self.rough[w], self.metal[w] = c, rough, metal
            return self
        self.col[w] += (c - self.col[w]) * m[..., None]
        self.rough[w] += (rough - self.rough[w]) * m
        self.metal[w] += (metal - self.metal[w]) * m
        return self

    def camo(self, items, soft=.02, mask=None, rough=.6):
        """items: [(colour, pattern), ...] or patterns that give colours (cells)"""
        P = lambda A, B: self.plan(A, B)
        for it in items:
            if callable(it):
                A, B = self.axes()
                c = it(*np.broadcast_arrays(*P(A, B)))
                self.fill(c, rough, 0, 1.0 if mask is None else mask)
                continue
            f = it[1]
            if getattr(f, "fine", False):
                d = f(*np.broadcast_arrays(*P(*self.axes()))).astype(F4)
            else:
                d = self.field(lambda A, B: f(*P(A, B)))
            sf = max(it[2] if len(it) > 2 else soft, self.res)
            k = np.clip(d / sf + .5, 0, 1)
            k = k * k * (3 - 2 * k)
            self.fill(it[0], rough, 0, k if mask is None else k * mask)
        return self

    def dots(self, pts, r, to="hi", value=1.0, ring=False, mode="max"):
        """stamps small round dots of radius r metres at points (a, b); to: hi, wash or an array"""
        pts = np.asarray(pts, float).reshape(-1, 2)
        im = getattr(self, to) if isinstance(to, str) else to
        x, y = (pts[:, 0] - self.a0) / self.res - .5, (pts[:, 1] - self.b0) / self.res - .5
        R = r / self.res
        k = int(math.ceil(R + .5))
        i, j = np.round(x).astype(int), np.round(y).astype(int)
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                d = np.hypot(i + dx - x, j + dy - y)
                c = np.clip(R + .5 - d, 0, 1)
                if ring:
                    c = np.minimum(c, np.clip(d - R + 1.6, 0, 1))
                elif to == "hi" and mode == "max":
                    c = c * np.sqrt(np.clip(1.15 - (d / max(R + .3, .6)) ** 2, 0, 1))
                m = (c > 0) & (i + dx >= 0) & (i + dx < self.w) & (j + dy >= 0) & (j + dy < self.h)
                if m.any():
                    ix = (j[m] + dy, i[m] + dx)
                    if value >= 0:
                        np.maximum.at(im, ix, (c[m] * value).astype(F4))
                    else:
                        np.minimum.at(im, ix, (c[m] * value).astype(F4))
        return self

    def along(self, pts, step):
        """points every step metres along a line"""
        p = np.asarray(pts, float)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        n = max(2, int(s[-1] / step) + 1)
        t = np.linspace(0, s[-1], n)
        return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)

    def line(self, pts, width=.005, depth=.6, dark=.75):
        """a joint between two panels"""
        self.todo.setdefault(("line", max(width / 2, self.res * .5), depth, dark), []).append(self.along(pts, self.res * .5))
        return self

    def rivets(self, pts, pitch=.03, r=.0035, high=.35, dark=.22):
        """a row of rivets along a line; high < 0: flush, sunk"""
        self.todo.setdefault(("rivets", max(r, self.res * .7), high, dark), []).append(self.along(pts, pitch))
        return self

    def flush(self):
        """stamps the joints and rivets collected so far, each kind in one go"""
        todo, self.todo = self.todo, {}
        for (kind, r, a, dark), l in todo.items():
            q = np.concatenate(l)
            if kind == "line":
                self.dots(q, r, "hi", -a, mode="flat")
                self.dots(q, r, "wash", dark)
            else:
                self.dots(q, r, "hi", a)
                self.dots(q, r + self.res * .8, "wash", dark, ring=True)
        return self

    def tape(self, pts, width=.045, high=.35):
        """glued strip of cloth over a rib"""
        q = self.along(pts, self.res * .8)
        self.dots(q, width / 2, "hi", high, mode="flat")
        return self

    def mark(self, art, U, V, size, win, rough=None, worn=0.0):
        """paints an Art; U, V = metres from its centre for the dots of the window"""
        c, a = art.draw(U / size, V / size, self.res / size)
        if worn:
            n = self.noise(.05, .05, 77, 3)[win]
            a = a * (1 - np.clip((n - 1 + worn * .75) * 9, 0, 1) * .8)
        self.col[win] += (c - self.col[win]) * a[..., None]
        if rough is not None:
            self.rough[win] += (rough - self.rough[win]) * a
        self.metal[win] *= 1 - a
        return self

    # ---- age
    def tone(self, mask, win, k, rough=0.0):
        """makes one panel lighter or darker"""
        self.col[win] *= 1 + (k * mask)[..., None]
        if rough:
            self.rough[win] += rough * mask

    def shade(self, k, color="#1a1712", win=None):
        """lays a colour over with strength k (array 0..1)"""
        w = win or (slice(None), slice(None))
        self.col[w] += (rgb(color) - self.col[w]) * k[..., None]
        return self

    def age(self, fade=.3, dirt=.3, flow="a", seed=0, tint="#8d8a80", grime="#2a241c"):
        """sun-bleached clouds, streaks along the air flow (a or b), dark joints"""
        n = self.noise(.5, .5, seed + 1, 3)
        self.shade(np.clip((n - .42) * 2.2, 0, 1) * fade * .38, tint)
        st = self.noise(*((.55, .018) if flow == "a" else (.018, .55)), seed + 2, 3)
        big = self.noise(.8, .8, seed + 3, 2)
        self.shade(np.clip((st - .5) * 2.6, 0, 1) * np.clip(big * 1.8 - .3, 0, 1) * dirt * .5, grime)
        self.shade(np.clip((.5 - st) * 2.4, 0, 1) * fade * .16, "#b9b6aa")
        fine = self.noise(.012, .012, seed + 4, 2)
        self.col *= (1 + (fine - .5) * .10)[..., None]
        self.rough += (n - .5) * .16 + (fine - .5) * .08
        return self

    def joints(self, strength=.7, color="#15130f", halo=.35):
        """darkens the panel joints; halo: a soft dirty border along them"""
        self.flush()
        if halo:
            k = max(2, int(.012 / self.res))
            g = blur(self.wash, k)
            self.shade(np.clip(g * 1.6, 0, 1) * halo * strength * self.noise(.3, .3, 9, 2), color)
        self.shade(np.clip(self.wash, 0, 1) * strength, color)
        return self

    def plume(self, p0, p1, w0, w1, strength=.7, color="#1c1814", seed=0, streaky=.6, light=None):
        """smoke, soot or oil carried from p0 to p1 (a, b), widening from w0 to w1. light: pale core colour (lead from the exhaust)"""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        m = max(w0, w1) * 1.6 + .02
        win = self.win(min(p0[0], p1[0]) - m, max(p0[0], p1[0]) + m, min(p0[1], p1[1]) - m, max(p0[1], p1[1]) + m)
        if win is None:
            return self
        A, B = self.axes(win)
        d = p1 - p0
        L = math.hypot(*d)
        e = d / L
        x, y = (A - p0[0]) * e[0] + (B - p0[1]) * e[1], (B - p0[1]) * e[0] - (A - p0[0]) * e[1]
        t = np.clip(x / L, 0, 1)
        w = w0 + (w1 - w0) * t ** .8
        k = np.exp(-(y / w) ** 2 * 1.4) * np.clip(x / (.4 * w0 + .01) + .6, 0, 1) * (1 - t) ** .9
        rg = np.random.default_rng(seed + 5)
        s = lerp_up(rg.random((max(3, int(m * 2 / max(.35 * w0, .008))), max(3, int(L / .5) + 2))).astype(F4), 200, 200)
        iy, ix = np.clip(((y / m + 1) * 100).astype(int), 0, 199), np.clip((t * 199).astype(int), 0, 199)
        k = k * (1 - streaky + streaky * s[iy, ix] * 1.5)
        k = np.clip(k * strength, 0, .96).astype(F4)
        self.shade(k, color, win)
        if light:
            c = np.exp(-(y / (w * .45)) ** 2) * np.clip(x / (w0 * 2), 0, 1) * (1 - t) ** 1.5 * strength * .5
            self.shade(np.clip(c * (.5 + s[iy, ix]), 0, .8).astype(F4), light, win)
        self.rough[win] += k * .25
        self.metal[win] *= 1 - k * .8
        return self

    def chips(self, near, amount=.5, color="#a9abab", rough=.38, metal=.9, size=.03, seed=0, primer=None, stretch=(1.6, 1)):
        """bare metal where paint is lost; near: array 0..1 (or window function) telling how likely"""
        n = self.noise(size * stretch[0], size * stretch[1], seed + 21, 3)
        k = np.clip((n + near * (.32 + .3 * amount) - 1.02 + .12 * amount) * 16, 0, 1) * (near > .01)
        if primer:
            p = np.clip((n + near * (.32 + .3 * amount) - .97 + .12 * amount) * 16, 0, 1) * (near > .01)
            self.fill(primer, .6, 0, p)
        self.fill(color, rough, metal, k)
        self.hi -= k * .12
        return self

    def near(self, pts, width):
        """1 on a line through points (a, b), fading to 0 within width metres"""
        q = self.along(pts, max(width * .4, self.res * 2))
        st = max(1, int(width / self.res / 8))
        r, c = self.h // st + 2, self.w // st + 2
        g = np.zeros((r, c), F4)
        x, y = (q[:, 0] - self.a0) / (self.a1 - self.a0) * (c - 1), (q[:, 1] - self.b0) / (self.b1 - self.b0) * (r - 1)
        R = width / self.res / st
        k = int(R) + 1
        i, j = np.round(x).astype(int), np.round(y).astype(int)
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                f = np.clip(1 - np.hypot(i + dx - x, j + dy - y) / R, 0, 1)
                m = (f > 0) & (i + dx >= 0) & (i + dx < c) & (j + dy >= 0) & (j + dy < r)
                np.maximum.at(g, (j[m] + dy, i[m] + dx), f[m].astype(F4))
        return lerp_up(g, self.h, self.w)

    # ---- to Blender
    def material(self, name=None, depth=.012, wobble=.0, coat=0.0, spec=.45, scale=1.0):
        """makes the textures and registers the material. depth: units per millimetre of relief; wobble: buckled sheet metal"""
        import bpy
        from . import mat
        self.flush()
        name = name or self.name
        c, o = image(name + "_col", self.col, True), image(name + "_orm", np.stack([self.rough, self.metal, self.hi / 3 + .5], -1), False, self.rng)

        def make(nm):
            n = mat.Net(nm)
            uv = n.put("ShaderNodeUVMap", {"uv_map": "UVMap"})

            def tex(im, kind="Linear"):
                t = n.t.nodes.new("ShaderNodeTexImage")
                t.image, t.extension, t.interpolation = im, "EXTEND", kind
                n.t.links.new(uv, t.inputs[0])
                return t.outputs[0]
            ro, me, hi = (n.put("ShaderNodeSeparateColor", None, k, Color=tex(o)) for k in range(3))
            hi = n.put("ShaderNodeSeparateColor", None, 2, Color=tex(o, "Cubic"))
            nm_ = None
            if wobble:
                nm_ = n.bump(n.noise(.9 / scale, 2, .5), .6, .12 * wobble)
                nm_ = n.bump(n.noise(3.1 / scale, 2, .5, seed=3), .5, .03 * wobble, nm_)
            nm_ = n.bump(hi, 1.0, depth * 3, nm_)
            return n.finish(tex(c), ro, me, nm_, Specular_IOR_Level=spec, Coat_Weight=coat, Coat_Roughness=.2)
        mat.define(name, make)
        return name


def blur(x, k):
    """box blur, twice"""
    for _ in range(2):
        for ax in (0, 1):
            n = x.shape[ax]
            c = np.cumsum(np.concatenate([np.zeros_like(np.take(x, [0], ax)), x], ax), ax, dtype=np.float64)
            hi, lo = np.minimum(np.arange(n) + k + 1, n), np.maximum(np.arange(n) - k, 0)
            x = ((np.take(c, hi, ax) - np.take(c, lo, ax)) / (2 * k + 1)).astype(F4)
    return x


def image(name, x, color=True, dither=None):
    """numpy picture (rows from bottom to top) -> Blender image; stays inside a saved .blend"""
    import bpy
    h, w = x.shape[:2]
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    im = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False, is_data=not color)
    px = np.ones((h, w, 4), F4)
    px[..., :3] = x
    if dither is not None:
        px[..., 2] += (dither.random((h, w), F4) - .5) / 255
    np.clip(px, 0, 1, out=px)
    im.pixels.foreach_set(px.ravel())
    im.update()
    if pack_all not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(pack_all)
    return im


def pack_all(*_):
    import bpy
    for im in bpy.data.images:
        if im.source == "GENERATED" and im.is_dirty:
            im.pack()
