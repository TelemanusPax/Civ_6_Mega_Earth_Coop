"""Drawing board for cloth patterns, badges and flags. Needs numpy only (no Blender), so patterns can be looked at quickly.
Canvas(w, h, px, ground): a sheet of w x h cm with px dots per cm; y goes up; tile=True: what leaves on one side comes in on the other.
Shapes are lists of closed outlines (n, 2) in cm; outlines turned the same way unite, an outline turned the other way is a hole. Colours are screen colours."""
import math, os, struct, zlib
import numpy as np
F4 = np.float32


# ---------------------------------------------------------------- colours
def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        c = "".join(x * 2 for x in c) if len(c) == 3 else c
        c = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return np.asarray(c, F4)[..., :3]


def hexa(c):
    return "#%02x%02x%02x" % tuple(int(round(float(np.clip(x, 0, 1)) * 255)) for x in rgb(c))


def blend(a, b, t):
    """colour between a and b"""
    a, b = rgb(a), rgb(b)
    return a + (b - a) * np.asarray(t, F4)[..., None] if np.ndim(t) else a + (b - a) * t


def shade(c, f):
    return np.clip(rgb(c) * f, 0, 1)


# ---------------------------------------------------------------- outlines
def turn2(P, deg):
    a = math.radians(deg)
    return np.asarray(P, float) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def area(l):
    x, y = l[..., 0], l[..., 1]
    return .5 * (x * np.roll(y, -1, -1) - np.roll(x, -1, -1) * y).sum(-1)


def ccw(l, sign=1):
    """outline (or a stack of outlines) turned counter-clockwise (sign -1: clockwise, a hole)"""
    l = np.asarray(l, float)
    if l.ndim == 2:
        return l if area(l) * sign >= 0 else l[::-1]
    f = area(l) * sign < 0
    l = l.copy()
    l[f] = l[f][:, ::-1]
    return l


def shapes(s):
    """whatever was given -> list of outlines"""
    if isinstance(s, np.ndarray):
        return [s]
    if len(s) and not isinstance(s[0], (int, float, np.number)) and len(s[0]) and isinstance(s[0][0], (int, float, np.number)):
        return [np.asarray(s, float)]
    out = []
    for x in s:
        out += shapes(x)
    return out


def place(s, at=(0, 0), scale=1.0, turn=0.0, flip=False):
    """moved copy: scale (number or (x, y)), flip (left-right), turn (degrees), then moved to at"""
    k = np.asarray(scale, float) * np.ones(2) * ((-1, 1) if flip else (1, 1))
    neg = k[0] * k[1] < 0
    out = []
    for l in shapes(s):
        q = turn2(np.asarray(l, float) * k, turn) + np.asarray(at, float)
        out.append(q[..., ::-1, :] if neg else q)
    return out


def many(s, places, scale=1.0, turn=0.0, flip=False):
    """copies at several places (x, y[, turn[, scale]])"""
    out = []
    for p in places:
        out += place(s, p[:2], scale * (p[3] if len(p) > 3 else 1), turn + (p[2] if len(p) > 2 else 0), flip)
    return out


def both(s, x=0.0):
    """shape and its mirror image about the upright line at x"""
    s = shapes(s)
    return s + [q + (2 * x, 0) for q in place(s, flip=True)]


def four(s):
    """mirrored to all four quarters round the origin"""
    s = both(s)
    return s + [np.asarray(q)[..., ::-1, :] * (1, -1) for q in s]


def clip_box(P, x0, y0, x1, y1):
    """outline cut off at a box"""
    for ax, lim, s in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        if len(P) < 3:
            break
        d = (P[:, ax] - lim) * s
        Q, e, out = np.roll(P, -1, 0), np.roll(d, -1), []
        for p, q, a, b in zip(P, Q, d, e):
            if a >= 0:
                out.append(p)
            if (a < 0) != (b < 0):
                out.append(p + (q - p) * (a / (a - b)))
        P = np.array(out, float).reshape(-1, 2)
    return P


def rosette(s, n, turn=0.0):
    """n copies round the origin"""
    out = []
    for k in range(n):
        out += place(s, turn=turn + 360 * k / n)
    return out


def hole(s):
    return [ccw(l, -1) for l in shapes(s)]


def circle(c=(0, 0), r=1.0, n=None):
    n = n or max(36, min(72, int(10 + np.max(r) * 14)))
    t = np.arange(n) * 2 * np.pi / n
    return np.stack([np.cos(t), np.sin(t)], 1) * r + np.asarray(c, float)


def ellipse(c, rx, ry, turn=0.0, n=40):
    return turn2(circle((0, 0), 1, n) * (rx, ry), turn) + np.asarray(c, float)


def ring(c, r, r2, n=None):
    return [circle(c, r, n), circle(c, r2, n)[::-1]]


def rect(x0, y0, x1, y1, round_=0.0):
    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    if not round_:
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    r = min(round_, (x1 - x0) / 2, (y1 - y0) / 2)
    out = []
    for cx, cy, a in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        t = np.radians(np.linspace(a, a + 90, 8))
        out.append(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1))
    return np.concatenate(out)


def bars(edges, x0, x1):
    """upright strips: edges = [(from, to), ...] across, x0..x1 along y"""
    return [rect(a, x0, b, x1) for a, b in edges]


def diamond(c, w, h=None):
    h = w if h is None else h
    return np.array([[w / 2, 0], [0, h / 2], [-w / 2, 0], [0, -h / 2]], float) + np.asarray(c, float)


def star(n=5, r=1.0, r2=None, c=(0, 0), turn=0.0):
    """r2: radius of the notches (default: the regular star)"""
    k = r2 if r2 is not None else r * (math.cos(2 * math.pi / n) / math.cos(math.pi / n) if n > 4 else .4)
    a = np.pi / 2 + math.radians(turn) + np.arange(2 * n) * np.pi / n
    q = np.where(np.arange(2 * n) % 2 == 0, r, k)
    return np.stack([np.cos(a) * q, np.sin(a) * q], 1) + np.asarray(c, float)


def curve(pts, n=10, closed=True):
    """soft line through points (Catmull-Rom); a point given as (x, y, 1) is a sharp corner"""
    if any(len(p) > 2 for p in pts):
        q = [tuple(p) + (0,) * (3 - len(p)) for p in pts]
        k = [i for i, p in enumerate(q) if p[2]]
        if closed:
            q = q[k[0]:] + q[:k[0]] + [q[k[0]]]
            k = [i for i, p in enumerate(q) if p[2]]
        else:
            k = sorted({0, len(q) - 1, *k})
        out = [curve([p[:2] for p in q[a:b + 1]], n, False)[:-1] for a, b in zip(k[:-1], k[1:])]
        return np.concatenate(out + ([] if closed else [np.array([q[-1][:2]], float)]))
    p = np.asarray(pts, float)
    if len(p) < 3 and not closed:
        t = np.linspace(0, 1, n + 1)[:, None]
        return p[0] + (p[-1] - p[0]) * t
    q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    a, b, c, d = (q[i:len(q) - 3 + i, None] for i in range(4))
    out = .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
    out = out.reshape(-1, 2)
    return out if closed else np.concatenate([out, p[-1:]])


def svg(d, scale=1.0, at=(0, 0), down=False, n=12):
    """outlines from a drawing text: M x,y L x,y H x V y C (cubic) S Q (quadratic) T A? Z; small letters relative. down: y goes down as on screens"""
    import re
    tk = re.findall(r"[MmLlHhVvCcSsQqTtZz]|-?\d*\.?\d+(?:e-?\d+)?", d)
    out, cur, p, s, i, cmd, last = [], [], np.zeros(2), np.zeros(2), 0, None, None
    t = np.linspace(0, 1, n + 1)[1:, None]
    num = lambda k: [float(x) for x in tk[i:i + k]]
    while i < len(tk):
        if tk[i].isalpha():
            cmd = tk[i]
            i += 1
        rel, c = cmd.islower(), cmd.upper()
        o = p if rel else np.zeros(2)
        if c == "Z":
            if len(cur) > 2:
                out.append(np.array(cur))
            cur, p, last = [], s.copy(), None
            continue
        k = dict(M=2, L=2, H=1, V=1, C=6, S=4, Q=4, T=2)[c]
        v = num(k)
        i += k
        if c == "M":
            if len(cur) > 2:
                out.append(np.array(cur))
            p = o + v
            s, cur, cmd, last = p.copy(), [p.copy()], "l" if rel else "L", None
        elif c in "LHV":
            p = o + v if c == "L" else np.array([o[0] + v[0], p[1]]) if c == "H" else np.array([p[0], o[1] + v[0]])
            cur.append(p.copy())
            last = None
        else:
            if c in "CS":
                a = o + v[:2] if c == "C" else 2 * p - last[1] if last is not None and last[0] == "C" else p
                b, e = (o + v[2:4], o + v[4:]) if c == "C" else (o + v[:2], o + v[2:])
                cur += list((1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * a + 3 * t * t * (1 - t) * b + t ** 3 * e)
                last = ("C", b)
            else:
                a = o + v[:2] if c == "Q" else 2 * p - last[1] if last is not None and last[0] == "Q" else p
                e = o + v[-2:]
                cur += list((1 - t) ** 2 * p + 2 * t * (1 - t) * a + t * t * e)
                last = ("Q", a)
            p = np.array(e, float)
    if len(cur) > 2:
        out.append(np.array(cur))
    k = np.array([1, -1 if down else 1]) * scale
    return [l * k + np.asarray(at, float) for l in out]


def thick(P, w=1.0, closed=False, cap="round", dots=None):
    """outlines of a line of width w (one number or one per point) through points; cap: round, flat, square"""
    P = np.asarray(P, float)
    w = np.broadcast_to(np.asarray(w, float), (len(P),)) / 2
    if closed:
        P, w = np.concatenate([P, P[:1]]), np.append(w, w[0])
    d = np.diff(P, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    ok = L > 1e-9
    a, b, wa, wb, d = P[:-1][ok], P[1:][ok], w[:-1][ok], w[1:][ok], d[ok] / L[ok][:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    if cap == "square" and len(a):
        a, b = a.copy(), b.copy()
        a[0] -= d[0] * wa[0]
        b[-1] += d[-1] * wb[-1]
    q = np.stack([a - n * wa[:, None], b - n * wb[:, None], b + n * wb[:, None], a + n * wa[:, None]], 1)
    out = [ccw(q)]
    m = dots or 12
    t = np.arange(m) * 2 * np.pi / m
    o = np.stack([np.cos(t), np.sin(t)], 1)[None]
    J, r = (P[:-1], w[:-1]) if closed else (P, w) if cap == "round" else (P[1:-1], w[1:-1])
    if len(J):
        out.append(J[:, None] + o * r[:, None, None])
    return out


def resample(P, step, closed=False):
    P = np.asarray(P, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    n = max(2, int(round(s[-1] / step)) + (0 if closed else 1))
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def blob(r=1.0, n=9, rough=.3, rng=None, stretch=1.0, c=(0, 0), turn=0.0, smooth=6):
    """irregular round outline"""
    g = rng if rng is not None else np.random.default_rng(0)
    a = (np.arange(n) + g.uniform(-.28, .28, n)) * 2 * np.pi / n
    q = r * (1 + rough * g.uniform(-1, 1, n))
    return turn2(curve(np.stack([np.cos(a) * q * stretch, np.sin(a) * q], 1), smooth), turn) + np.asarray(c, float)


def spiral(c=(0, 0), r=1.0, turns=1.5, start=0.0, r0=.12, n=60, hand=1):
    """line winding out from the centre"""
    t = np.linspace(0, 1, n)
    a = math.radians(start) + hand * t * turns * 2 * np.pi
    q = r0 * r + (r - r0 * r) * t
    return np.stack([np.cos(a) * q, np.sin(a) * q], 1) + np.asarray(c, float)


# ---------------------------------------------------------------- filling
def cover(loops, W, H, sub=5):
    """share of every dot covered by the outlines (in dots, row 0 at the bottom)"""
    A, B = [], []
    for l in loops:
        l = np.asarray(l, float)
        l = l[None] if l.ndim == 2 else l
        A.append(l.reshape(-1, 2)), B.append(np.roll(l, -1, 1).reshape(-1, 2))
    a, b = np.concatenate(A), np.concatenate(B)
    up = b[:, 1] > a[:, 1]
    lo, hi = np.where(up[:, None], a, b), np.where(up[:, None], b, a)
    k0, k1 = (np.ceil(np.clip(q[:, 1], 0, H) * sub - .5).astype(np.int64) for q in (lo, hi))
    n = np.maximum(k1 - k0, 0)
    if not n.sum():
        return np.zeros((H, W), F4)
    e = np.repeat(np.arange(len(n)), n)
    k = np.arange(len(e)) - np.repeat(np.cumsum(n) - n, n) + k0[e]
    y = (k + .5) / sub
    x = lo[e, 0] + (y - lo[e, 1]) * (hi[e, 0] - lo[e, 0]) / (hi[e, 1] - lo[e, 1])
    x = np.clip(x, 0, W)
    i = x.astype(np.int64)
    f = x - i
    s = np.where(up[e], -1.0, 1.0) / sub
    ix = (k // sub) * (W + 2) + i
    m = (H * (W + 2))
    acc = np.bincount(ix, s * (1 - f), m) + np.bincount(ix + 1, s * f, m + 1)[:m]
    c = np.cumsum(acc.reshape(H, W + 2), 1)[:, :W]
    return np.clip(np.abs(c), 0, 1).astype(F4)


class Canvas:
    def __init__(self, w, h=None, px=20.0, ground="#808080", tile=True, alpha=False):
        h = w if h is None else h
        self.w, self.h, self.tile = float(w), float(h), tile
        self.W, self.H = max(1, int(round(w * px))), max(1, int(round(h * px)))
        self.kx, self.ky = self.W / self.w, self.H / self.h
        self.px = px
        self.img = np.zeros((self.H, self.W, 3), F4) + rgb(ground)
        self.hi = np.zeros((self.H, self.W), F4)                # relief 0..1
        self.al = np.zeros((self.H, self.W), F4) if alpha else None
        self.gl = None                                          # gloss 0..1
        self.me = None                                          # metal thread 0..1

    @staticmethod
    def of(img, w, h=None, hi=None, gl=None, me=None, tile=True):
        """a finished picture (rows from the bottom) as a sheet w x h cm"""
        img = np.asarray(img, F4)
        H, W = img.shape[:2]
        c = Canvas.__new__(Canvas)
        c.w, c.h, c.tile, c.W, c.H = float(w), float(w * H / W if h is None else h), tile, W, H
        c.kx, c.ky, c.px = W / c.w, H / c.h, W / c.w
        c.img, c.al = img[..., :3].copy(), img[..., 3].copy() if img.shape[2] > 3 else None
        c.hi = np.zeros((H, W), F4) if hi is None else np.asarray(hi, F4)
        c.gl, c.me = gl, me
        return c

    # ---- places
    def xy(self):
        """cm of every dot"""
        return np.meshgrid((np.arange(self.W) + .5) / self.kx, (np.arange(self.H) + .5) / self.ky)

    def _cut(self, s):
        """share covered in a window, and the pieces of the sheet it falls on"""
        L = [np.asarray(l, float) * (self.kx, self.ky) for l in shapes(s)]
        if not L:
            return None, []
        lo = np.min([l.reshape(-1, 2).min(0) for l in L], 0)
        hi = np.max([l.reshape(-1, 2).max(0) for l in L], 0)
        x0, y0, x1, y1 = int(math.floor(lo[0])) - 1, int(math.floor(lo[1])) - 1, int(math.ceil(hi[0])) + 1, int(math.ceil(hi[1])) + 1
        if not self.tile:
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
            if x1 <= x0 or y1 <= y0:
                return None, []
        m = cover([l - (x0, y0) for l in L], x1 - x0, y1 - y0)
        out = []
        for ty in range(y0 // self.H, (y1 - 1) // self.H + 1):
            a, b = max(y0, ty * self.H), min(y1, (ty + 1) * self.H)
            for tx in range(x0 // self.W, (x1 - 1) // self.W + 1):
                c, d = max(x0, tx * self.W), min(x1, (tx + 1) * self.W)
                out.append(((slice(a - ty * self.H, b - ty * self.H), slice(c - tx * self.W, d - tx * self.W)), (slice(a - y0, b - y0), slice(c - x0, d - x0))))
        return m, out

    def mask(self, s):
        """share of every dot covered by the shape"""
        out = np.zeros((self.H, self.W), F4)
        m, parts = self._cut(s)
        for to, fr in parts:
            out[to] = np.maximum(out[to], m[fr])
        return out

    def depth(self, s, step=4):
        """cm from the outline of a shape, > 0 inside, < 0 outside"""
        w, h = max(8, self.W // step), max(8, self.H // step)
        X, Y = np.meshgrid((np.arange(w) + .5) * self.w / w, (np.arange(h) + .5) * self.h / h)
        P = np.stack([X.ravel(), Y.ravel()], 1).astype(F4)
        d = np.full(len(P), 1e9, F4)
        for l in shapes(s):
            for l in (l if np.ndim(l) == 3 else [l]):
                for ox in ((-self.w, 0, self.w) if self.tile else (0,)):
                    for oy in ((-self.h, 0, self.h) if self.tile else (0,)):
                        A = np.asarray(l, F4) + np.array([ox, oy], F4)
                        lo, hi = A.min(0), A.max(0)
                        if (ox or oy) and (hi[0] < -self.w * .4 or lo[0] > self.w * 1.4 or hi[1] < -self.h * .4 or lo[1] > self.h * 1.4):
                            continue
                        E = np.roll(A, -1, 0) - A
                        for i in range(0, len(A), 40):
                            a, e = A[None, i:i + 40], E[None, i:i + 40]
                            q = P[:, None] - a
                            t = np.clip((q * e).sum(2) / np.maximum((e * e).sum(2), 1e-9), 0, 1)
                            d = np.minimum(d, ((q - e * t[..., None]) ** 2).sum(2).min(1))
        d = enlarge(np.sqrt(d).reshape(h, w), self.H, self.W)
        return np.where(self.mask(s) > .5, d, -d)

    # ---- painting
    def fill(self, s, color, hi=None, gloss=None, metal=None, a=1.0):
        """color: a colour, or a picture as large as the sheet (h, w, 3), or None to rub out (alpha)"""
        m, parts = self._cut(s)
        for to, fr in parts:
            self._lay(m[fr] * a, color, to, hi, gloss, metal)
        return self

    def lay(self, m, color, hi=None, gloss=None, metal=None):
        """paints through a mask (h, w)"""
        self._lay(np.asarray(m, F4), color, (slice(None), slice(None)), hi, gloss, metal)
        return self

    def _lay(self, m, color, w, hi, gloss, metal):
        if color is None:
            if self.al is not None:
                self.al[w] *= 1 - m
            return
        c = color if isinstance(color, np.ndarray) and color.ndim == 3 else rgb(color)
        c = c[w] if c.ndim == 3 and c.shape[:2] == (self.H, self.W) else c
        if self.al is not None:                                 # over
            al = self.al[w]
            t = al + m - al * m
            k = np.where(t > 0, m / np.maximum(t, 1e-6), 0)
            self.img[w] += (c - self.img[w]) * k[..., None]
            self.al[w] = t
        else:
            self.img[w] += (c - self.img[w]) * m[..., None]
        for n, v in (("hi", hi), ("gl", gloss), ("me", metal)):
            if v is not None:
                if getattr(self, n) is None:
                    setattr(self, n, np.zeros((self.H, self.W), F4))
                x = getattr(self, n)
                v = v[w] if np.ndim(v) == 2 else v
                x[w] += (v - x[w]) * m

    def line(self, P, w, color, closed=False, cap="round", **kw):
        return self.fill(thick(P, w, closed, cap), color, **kw)

    def dots(self, pts, r, color, **kw):
        pts = np.asarray(pts, float).reshape(-1, 2)
        r = np.broadcast_to(np.asarray(r, float), (len(pts),))
        n = max(8, min(28, int(8 + r.max() * self.px * .8)))
        t = np.arange(n) * 2 * np.pi / n
        return self.fill([pts[:, None] + np.stack([np.cos(t), np.sin(t)], 1)[None] * r[:, None, None]], color, **kw)

    def draw(self, layers, pal, at=(0, 0), scale=1.0, turn=0.0, flip=False, **kw):
        """a motif = [(shape, key), ...] painted from the back to the front; pal[key] = colour (None: left out)"""
        for q in layers:
            col = pal[q[1]]
            if col is not None:
                self.fill(place(q[0], at, scale, turn, flip), col, **{**(q[2] if len(q) > 2 else {}), **kw})
        return self

    def image(self):
        """colours, or colours and alpha"""
        return np.clip(self.img if self.al is None else np.dstack([self.img, self.al]), 0, 1)


# ---------------------------------------------------------------- random fields that repeat
def grid_noise(g, H, W):
    """periodic small array -> smooth H x W"""
    r, c = g.shape
    y, x = (np.arange(H) + .5) / H * r, (np.arange(W) + .5) / W * c
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    f, k = (y - i).astype(F4), (x - j).astype(F4)
    w = lambda t: np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3]) / 6      # cubic B-spline
    a, b = w(f), w(k)
    rows = sum(g[(i + n - 1) % r] * a[n][:, None] for n in range(4))
    return sum(rows[:, (j + n - 1) % c] * b[n][None] for n in range(4)).astype(F4)


def noise(H, W, cells=(8, 8), seed=0, oct=1, keep=.5):
    """smooth random field, about -1..1, repeating; cells = (rows, columns) of blotches"""
    r = np.random.default_rng(seed)
    cells = (cells, cells) if np.isscalar(cells) else cells
    out, a, tot = 0, 1.0, 0
    for k in range(oct):
        n = (max(1, int(round(cells[0] * 2 ** k))), max(1, int(round(cells[1] * 2 ** k))))
        g = r.random(n).astype(F4)
        out = out + a * (grid_noise(g, H, W) if n[0] < H and n[1] < W else np.tile(g, (H // n[0] + 1, W // n[1] + 1))[:H, :W] * .5 + .25)
        tot += a * a
        a *= keep
    out = out - out.mean()
    return out / max(float(out.std()), 1e-6) * .42


def enlarge(x, H, W):
    """small repeating picture -> H x W, softened between the dots"""
    h, w = x.shape
    y, z = (np.arange(H) + .5) / H * h - .5, (np.arange(W) + .5) / W * w - .5
    i, j = np.floor(y).astype(int), np.floor(z).astype(int)
    f, g = (y - i).astype(F4)[:, None], (z - j).astype(F4)[None]
    a, b = x[i % h] * (1 - f) + x[(i + 1) % h] * f, None
    return a[:, j % w] * (1 - g) + a[:, (j + 1) % w] * g


def warp(x, dx, dy):
    """picture with every dot fetched from dx, dy dots away (repeating, between dots)"""
    H, W = x.shape[:2]
    j, i = np.meshgrid(np.arange(W, dtype=F4), np.arange(H, dtype=F4))
    X, Y = j + dx, i + dy
    x0, y0 = np.floor(X).astype(int), np.floor(Y).astype(int)
    fx, fy = X - x0, Y - y0
    if x.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a, b, c, d = x0 % W, (x0 + 1) % W, y0 % H, (y0 + 1) % H
    return ((x[c, a] * (1 - fx) + x[c, b] * fx) * (1 - fy) + (x[d, a] * (1 - fx) + x[d, b] * fx) * fy).astype(F4)


def blur(x, k, axes=(0, 1)):
    """soft, repeating; k = radius in dots"""
    k = int(round(k))
    if k < 1:
        return x
    for _ in range(2):
        for ax in axes:
            n = x.shape[ax]
            r = min(k, (n - 1) // 2)
            y = np.concatenate([np.take(x, range(n - r - 1, n), ax), x, np.take(x, range(0, r), ax)], ax)
            c = np.cumsum(y, ax, dtype=np.float64)
            x = ((np.take(c, range(2 * r + 1, n + 2 * r + 1), ax) - np.take(c, range(0, n), ax)) / (2 * r + 1)).astype(F4)
    return x


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- threads
def threads(n, spread=.06, seed=0, run=3):
    """brightness of n neighbouring threads (hand-spun yarn is uneven), repeating"""
    r = np.random.default_rng(seed)
    a = r.normal(0, 1, n)
    b = blur(r.normal(0, 1, n)[:, None], run, (0,))[:, 0]
    return (1 + spread * (.7 * a + b / max(b.std(), 1e-6) * .7)).astype(F4)


WEAVE = dict(plain=lambda i, j: (i + j) % 2 < 1, twill=lambda i, j: (i + j) % 4 < 2, twill3=lambda i, j: (i + j) % 4 < 3, herring=lambda i, j: (i + np.where(j // 16 % 2 == 0, j, -j)) % 4 < 2,
             satin=lambda i, j: (i * 3 + j) % 8 < 7, basket=lambda i, j: (i // 2 + j // 2) % 2 < 1, warp=lambda i, j: (i + j) % 6 < 5, weft=lambda i, j: (i + j) % 6 < 1)


def woven(warp_, weft, kind="twill", k=1, uneven=.05, seed=0, gap=.16):
    """cloth thread by thread: warp_ (n, 3) colours of the upright threads, weft (m, 3) of the lying ones -> picture (m*k, n*k, 3) and which thread is on top.
    k = dots per thread; gap = darkness between threads (k > 1)"""
    n, m = len(warp_), len(weft)
    i, j = np.mgrid[0:m, 0:n]
    top = WEAVE[kind](i, j)
    a = rgb(warp_) * threads(n, uneven, seed)[:, None]
    b = rgb(weft) * threads(m, uneven, seed + 1)[:, None]
    x = np.where(top[..., None], a[None], b[:, None])
    if k > 1:
        x, t = np.repeat(np.repeat(x, k, 0), k, 1), np.repeat(np.repeat(top, k, 0), k, 1)
        f = (np.arange(k) + .5) / k * 2 - 1
        r = 1 - gap * f ** 2 * 1.6
        x = x * np.where(t, np.tile(r, n)[None], np.tile(r, m)[:, None])[..., None]
        top = t
    return np.clip(x, 0, 1).astype(F4), top


def chart(rows, colors, cell=(1, 1), mirror=False, down=False):
    """woven or beaded design written as text: one letter per stitch (first row = top) -> array of colours (rows from the bottom), one dot per stitch.
    colors = {letter: colour}; mirror: the rows are the left half including the middle; down: the rows are the upper half"""
    R = [r for r in (rows.split() if isinstance(rows, str) else rows) if r]
    n = max(map(len, R))
    R = [r.ljust(n, ".") for r in R]
    if mirror:
        R = [r + r[-2::-1] for r in R]
    if down:
        R = R + R[-2::-1]
    P = {k: rgb(v) for k, v in colors.items()}
    x = np.array([[P[c] for c in r] for r in R], F4)[::-1]
    return np.repeat(np.repeat(x, cell[1], 0), cell[0], 1)


def grow(x, w, h):
    """enlarges a small picture to w x h dots without softening"""
    H, W = x.shape[:2]
    return x[(np.arange(h) * H // h)[:, None], (np.arange(w) * W // w)[None]]


# ---------------------------------------------------------------- files
def save_png(path, x):
    """picture (h, w), (h, w, 3) or (h, w, 4) with 0..1, row 0 at the bottom; written in one go"""
    q = np.clip(np.asarray(x) * 255 + .5, 0, 255).astype(np.uint8)[::-1]
    q = q[..., None] if q.ndim == 2 else q
    h, w, c = q.shape
    raw = np.concatenate([np.full((h, 1), 1, np.uint8), np.diff(np.concatenate([np.zeros((h, 1, c), np.uint8), q], 1), axis=1).reshape(h, -1)], 1)
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    data = b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, {1: 0, 3: 2, 4: 6}[c], 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw.tobytes(), 4)) + ch(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
    for i in range(20):
        try:
            os.replace(tmp, path)
            return path
        except OSError:                                         # someone is reading it at this moment
            import time
            time.sleep(.1)
    if os.path.exists(path):
        os.remove(tmp)
    return path


# ---------------------------------------------------------------- letters and characters
def word(txt, h=1.0, stroke=.17, width=.62, gap=.15, slant=0.0, soft=.5, cut=False, at=(0, 0), align="center"):
    """outlines of a word h cm high (letters of livery.py): block letters for titles and flags"""
    from .livery import glyph
    out, x = [], 0.0
    for ch in txt.upper():
        if ch == " ":
            x += width * .7 + gap
            continue
        g, w = glyph(ch, width, stroke, soft, cut)
        for q in g:
            if isinstance(q, np.ndarray):
                q = clip_box(ccw(q), 0, 0, w, 1)
                if len(q) > 2:
                    out.append(q + (x, 0))
                continue
            a, b, e0, e1 = np.asarray(q[0], float), np.asarray(q[1], float), q[2], q[3]
            d = b - a
            L = math.hypot(*d)
            d = d / L if L > 1e-6 else np.array([1.0, 0])
            n = np.array([-d[1], d[0]]) * stroke / 2
            a2, b2 = a - d * (e0 or 0), b + d * (e1 or 0)
            c = clip_box(ccw(np.array([a2 - n, b2 - n, b2 + n, a2 + n])), 0, 0, w, 1)      # strokes end at the edge of the letter's box
            if len(c) > 2:
                out.append(c + (x, 0))
            for p, e in ((a, e0), (b, e1)):
                if e is None:
                    out.append(circle(p, stroke / 2, 16) + (x, 0))
        x += w + gap
    W = x - gap
    sh = {"center": W / 2, "left": 0, "right": W}[align]
    return [np.stack([(l[..., 0] - sh + (l[..., 1] - .5) * math.tan(math.radians(slant))) * h + at[0], (l[..., 1] - .5) * h + at[1]], -1) for l in out]


# brush strokes of Chinese characters in a box 0..100 (y up): each stroke = points with a width; h = lying, v = upright, dots and sweeps taper
HAN = {
    "勇": ["22,93 74,93 48,78|6 6 4", "50,86 50,72|5 4", "25,76 25,38|6 5", "25,76 75,76 75,38|6 7 6", "25,63 73,63|5 5", "25,51 73,51|5 5", "50,76 50,40|5 5", "12,30 86,30 82,8 70,3|7 7 6 3", "48,40 44,22 30,9 14,2|7 6 5 2"],
    "兵": ["72,93 50,88 32,85|3 6 6", "34,86 32,42|6 6", "34,66 80,66|5 6", "64,66 64,42|5 5", "8,40 92,40|6 7", "38,30 28,16 12,4|7 6 2", "62,30 74,16 88,5|3 7 7"],
    "卒": ["46,97 54,88|4 7", "16,82 84,82|6 7", "34,78 26,64 12,52|6 5 2", "32,68 42,58|3 6", "68,78 58,64 48,54|6 5 2", "64,68 80,55|3 6", "8,38 92,38|6 7", "50,52 50,0|6 5"],
    "民": ["22,92 78,92 78,68|6 6 5", "22,68 78,68|5 5", "22,92 22,10 44,22|7 7 2", "22,44 88,44|5 6", "52,68 60,36 76,12 90,6 92,20|6 6 6 5 2"],
    "太": ["10,64 90,64|6 7", "50,95 48,62 34,28 8,4|7 7 6 2", "50,60 64,28 92,5|3 6 8", "42,18 54,8|3 7"],
    "平": ["16,90 84,90|6 7", "30,78 38,62|3 6", "70,80 60,62|6 3", "6,46 94,46|6 7", "50,90 50,0|7 6"],
    "團": ["10,95 10,3|6 6", "10,95 90,95 90,3|6 7 6", "10,6 90,6|6 6", "50,90 50,40|5 5", "28,82 72,82|4 4", "32,72 68,72 68,52 32,52 32,72|4 4 4 4 4", "32,62 68,62|4 4", "24,43 76,43|4 4", "62,40 62,16 52,18|4 4 2", "26,32 74,32|4 4", "36,28 44,20|3 5"],
    "練": ["30,96 18,80 34,78 14,58|6 5 5 4", "14,58 42,62|4 5", "28,56 28,6|6 5", "14,40 8,18|5 2", "40,42 46,26|3 5", "50,88 94,88|5 6", "56,72 56,48 88,48 88,72 56,72|5 5 5 5 5", "56,60 88,60|4 4", "72,97 72,2|6 5", "70,46 60,26 46,12|5 4 2", "74,46 84,26 97,12|3 5 6"],
    "鄉": ["28,95 12,72 28,70 8,46|6 5 5 4", "28,62 20,36 6,10|5 4 2", "40,90 62,90 62,54 40,54|5 5 5 5", "40,72 62,72|4 4", "40,90 40,22 58,32|6 6 2", "52,46 66,22|3 6", "74,92 74,2|6 5", "74,92 94,92 84,66 96,46 90,26 80,28|5 6 5 6 5 2"],
    "清": ["12,92 22,80|3 7", "6,66 18,56|3 7", "8,8 24,34|7 2", "36,88 92,88|4 5", "40,76 88,76|4 4", "32,63 96,63|4 5", "64,97 64,63|5 4", "44,52 44,4|5 4", "44,52 84,52 84,6 74,8|5 5 5 2", "44,38 84,38|4 4", "44,24 84,24|4 4"],
    "令": ["50,97 32,72 6,54|7 5 2", "50,95 68,72 94,56|3 6 7", "40,68 54,58|3 6", "26,46 74,46 56,22|6 6 4", "40,24 60,4|3 7"],
    "順": ["16,92 14,40 6,8|6 5 2", "28,86 28,20|5 5", "42,94 42,4|6 5", "50,90 94,90|5 6", "72,90 66,76|4 4", "56,74 56,24|5 5", "56,74 88,74 88,24|5 5 5", "56,58 88,58|4 4", "56,42 88,42|4 4", "56,26 88,26|4 4", "66,22 48,2|5 2", "78,22 94,4|3 6"],
    "天": ["16,88 84,88|6 7", "8,56 92,56|6 7", "50,88 46,54 30,22 6,4|7 7 5 2", "50,54 66,24 94,5|3 6 8"],
    "国": ["10,94 10,3|6 6", "10,94 90,94 90,3|6 7 6", "10,6 90,6|6 6", "28,78 72,78|5 5", "32,52 68,52|4 4", "24,24 76,24|5 5", "50,78 50,24|5 5", "58,42 66,33|3 5"],
    "誠": ["20,96 28,88|3 6", "6,80 42,80|4 5", "12,66 36,66|4 4", "12,54 36,54|4 4", "12,40 12,10|5 4", "12,40 36,40 36,10|4 4 4", "12,14 36,14|4 4", "52,76 94,76|4 5", "54,76 52,36 42,6|5 5 2", "54,54 70,54 68,22 60,24|4 4 4 2", "72,96 78,50 88,14 96,8 97,24|5 5 6 5 2", "92,58 78,26 62,6|5 4 2", "82,96 90,87|3 5"],
    "大": ["8,62 92,62|6 7", "50,95 48,60 34,28 8,4|7 7 6 2", "50,60 66,28 93,5|3 6 8"],
    "同": ["12,92 12,2|6 5", "12,92 88,92 88,4 76,8|6 7 6 2", "28,72 72,72|5 5", "32,54 32,24|5 4", "32,54 68,54 68,24|5 5 4", "32,28 68,28|4 4"],
    "軍": ["12,88 9,72|5 3", "12,88 90,88 84,74|5 5 2", "24,73 76,73|5 5", "28,61 28,29|5 5", "28,61 72,61 72,29|5 5 5", "28,45 72,45|4 4", "28,30 72,30|4 4", "7,16 93,16|5 6", "50,80 50,0|6 5"],
    "八": ["44,84 36,50 10,14|6 6 2", "54,88 64,50 92,12|4 7 6"],
    "路": ["12,92 12,66|4 4", "12,92 40,92 40,66|4 5 4", "12,66 40,66|4 4", "27,66 27,14|4 4", "27,42 44,42|4 4", "12,44 12,12|4 4", "4,8 46,18|2 5", "66,96 58,76 46,62|5 4 2", "62,86 88,86 72,60 48,44|4 5 4 2", "62,74 78,58 97,44|3 5 6", "58,38 58,4|4 4", "58,38 88,38 88,4|4 5 4", "58,8 88,8|4 4"],
    "義": ["32,98 38,88|3 5", "68,98 60,88|5 2", "18,84 82,84|5 5", "26,73 74,73|4 5", "10,61 90,61|5 6", "50,84 50,61|5 5", "40,54 16,47|4 2", "6,36 94,36|5 5", "28,50 28,4 18,10|5 5 2", "8,16 44,26|2 4", "58,56 64,28 80,6 90,4 92,16|5 6 6 5 2", "84,30 66,16 48,4|5 4 2", "76,54 86,46|3 5"],
    "和": ["40,92 18,82|6 2", "6,66 50,66|5 5", "29,86 29,4|6 5", "27,64 8,32|5 2", "31,60 48,40|3 5", "60,74 60,16|5 5", "60,74 92,74 92,16|5 6 5", "60,22 92,22|5 5"],
    "山": ["50,95 50,10|7 6", "16,62 16,10 84,10|6 6 6", "84,64 84,4|7 5"],
}


def brush(ch, h=1.0, at=(0, 0), bold=1.0):
    """a Chinese character h cm high drawn with brush strokes (see HAN)"""
    out = []
    for s in HAN[ch]:
        p, w = s.split("|")
        P = np.array([[float(x) for x in q.split(",")] for q in p.split()])
        w = np.array([float(x) for x in w.split()]) * 1.45 * bold
        straight = len(P) == 2
        if straight or all(min(abs(a - b)) < 7 for a, b in zip(P[:-1], P[1:])):
            t = np.linspace(0, 1, 9)
            Q, W = [], []
            for a, b, u, v in zip(P[:-1], P[1:], w[:-1], w[1:]):
                x = a + (b - a) * t[:, None]
                Q.append(x), W.append((u + (v - u) * t) * (1 - .22 * np.sin(np.pi * t)))
            Q, W = np.concatenate(Q), np.concatenate(W)
        else:
            Q = curve(P, 8, False)
            W = np.interp(np.linspace(0, 1, len(Q)), np.linspace(0, 1, len(w)), w)
        out += thick((Q - 50) / 100 * h + np.asarray(at, float), W / 100 * h, dots=10)
    return out
