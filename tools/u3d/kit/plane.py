"""Aeroplanes 1914-1965: biplanes, fighters, bombers, float planes, early jets. See GUIDE_plane.md.
Everything is in METRES in the plane's own space: x forward with the nose tip at 0 (so all behind it is negative), y to the left, z up from the thrust line.
Plane turns metres into game units, places the bones, paints the skins (livery.py) and gives back a Figure."""
import math
import numpy as np
from . import livery, mat
from .core import *
from .livery import *
from .livery import Sheet
from .figure import Figure
from .figure import rig as rig_of
from .sdf import Sculpt

DARK = "paint #1c1d1c rough=.8 wear=0 dirt=0 streak=0"


# ================================================================ airfoils
def _tab(x, up, lo):
    return lambda c: (np.interp(c, x, up), np.interp(c, x, lo))


_X = [0, .0125, .025, .05, .075, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1]
FOILS = dict(
    raf15=_tab(_X, [.0120, .0290, .0390, .0520, .0600, .0660, .0730, .0765, .0780, .0745, .0685, .0600, .0490, .0360, .0215, .0135, .004], [.0120, .0030, .0010, .0000, .0010, .0022, .0048, .0070, .0098, .0106, .0098, .0078, .0052, .0026, .0006, .0, .0]),
    clarky=_tab(_X, [.035, .0545, .065, .079, .0885, .096, .1069, .1136, .117, .114, .1052, .0915, .0735, .0522, .028, .0149, .002], [.035, .0193, .0147, .0093, .0063, .0042, .0015, .0003, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    gott298=_tab(_X, [.034, .062, .076, .0975, .111, .121, .134, .1405, .140, .1305, .1155, .0965, .0755, .0520, .0270, .0140, .002], [.034, .013, .008, .003, .001, 0, 0, .001, .004, .006, .007, .0065, .0055, .004, .002, .001, 0]))


def foil(spec, c):
    """heights of the upper and lower side at the chord fractions c. spec: NACA number ('2213', '23015', '0009'), 'lam15' (laminar, 15 % thick) or a name in FOILS"""
    c = np.asarray(c, float)
    if spec in FOILS:
        return FOILS[spec](c)
    if spec.startswith("lam"):                                  # thickest at 42 % of the chord, sharp nose
        t = float(spec[3:]) / 100
        x = np.array([0, .005, .0125, .025, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1])
        y = np.array([0, .078, .118, .160, .220, .302, .362, .409, .471, .5, .489, .432, .335, .211, .085, .004])
        q = np.interp(np.sqrt(c), np.sqrt(x), y) * t
        m = .015 * 4 * c * (1 - c)
        return m + q, m - q
    t = float(spec[-2:]) / 100
    q = 5 * t * (.2969 * np.sqrt(c) - .126 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1036 * c ** 4)
    if len(spec) == 5:
        m, k = {"210": (.0580, 361.4), "220": (.1260, 51.64), "230": (.2025, 15.957), "240": (.29, 6.643), "250": (.391, 3.23)}[spec[:3]]
        y = np.where(c < m, k / 6 * (c ** 3 - 3 * m * c * c + m * m * (3 - m) * c), k * m ** 3 / 6 * (1 - c))
    else:
        m, p = int(spec[0]) / 100, int(spec[1]) / 10
        y = np.where(c < p, m / max(p, 1e-3) ** 2 * (2 * p * c - c * c), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * c - c * c)) if m else 0 * c
    return y + q, y - q


# ================================================================ bodies
class Hull:
    """streamlined body along x. rows: (x, half width, z bottom, z top[, z of the widest place, squareness above, squareness below]).
    squareness 2 = ellipse, 1.5 = ridge, 4 = box with round corners. y: place beside the centre line (engine nacelles, tanks)"""

    def __init__(self, rows, y=0.0, K=360, J=240):
        r = [list(q) + [None, 2.2, 2.2][len(q) - 4:] for q in rows]
        r = [[(q[2] + q[3]) / 2 if v is None else v for v in q] for q in r]
        r = np.array(sorted(r, key=lambda q: q[0]), float)
        d = np.hypot(np.diff(r[:, 0]), np.hypot(np.diff(r[:, 1]), np.diff(r[:, 3] - r[:, 2]) / 2))
        t = np.concatenate([[0], np.cumsum(np.maximum(d, 1e-6))])
        T = spline_table(np.c_[t, r], K)[:, 1:]                 # along the outline, so round noses come out round
        T[:, 0] = np.maximum.accumulate(T[:, 0] + np.arange(K) * 1e-9)
        self.X, self.y, self.J = T[:, 0], y, J
        th = np.linspace(0, np.pi, 361)[None]
        w, zb, zt, zw, ku, kl = (T[:, i:i + 1] for i in range(1, 7))
        s, c, up = np.sin(th), np.cos(th), th <= np.pi / 2
        k = 2 / np.where(up, ku, kl)
        Y = w * np.clip(s, 0, 1) ** k
        Z = zw + np.where(up, zt - zw, zw - zb) * np.sign(c) * np.abs(c) ** k
        L = np.concatenate([np.zeros((K, 1)), np.cumsum(np.hypot(np.diff(Y, axis=1), np.diff(Z, axis=1)), 1)], 1)
        f = np.linspace(0, 1, J + 1)
        self.G = np.maximum(L[:, -1], 1e-5)                     # half way round
        self.Y = np.stack([np.interp(f * l[-1], l, q) for l, q in zip(L, Y)])
        self.Z = np.stack([np.interp(f * l[-1], l, q) for l, q in zip(L, Z)])
        self.x0, self.x1, self.gmax = self.X[0], self.X[-1], self.G.max()

    def _k(self, x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self.X, x) - 1, 0, len(self.X) - 2)
        return i, np.clip((x - self.X[i]) / np.maximum(self.X[i + 1] - self.X[i], 1e-9), 0, 1)

    def girth(self, x):
        """half way round the body at x"""
        return np.interp(x, self.X, self.G)

    def surf(self, x, b):
        """point of the skin at x, b metres along the skin from the top line (+ left, - right)"""
        x, b = np.broadcast_arrays(np.asarray(x, float), np.asarray(b, float))
        i, t = self._k(x)
        f = np.clip(np.abs(b) / (self.G[i] * (1 - t) + self.G[i + 1] * t), 0, 1) * self.J
        j = np.minimum(f.astype(int), self.J - 1)
        h = f - j
        g = lambda M: (M[i, j] * (1 - h) + M[i, j + 1] * h) * (1 - t) + (M[i + 1, j] * (1 - h) + M[i + 1, j + 1] * h) * t
        return np.stack([x, g(self.Y) * np.where(b < 0, -1, 1) + self.y, g(self.Z)], -1)

    def normal(self, x, b, e=.012):
        x, b = np.broadcast_arrays(np.asarray(x, float), np.asarray(b, float))
        dx = self.surf(np.minimum(x + e, self.x1), b) - self.surf(np.maximum(x - e, self.x0), b)
        db = self.surf(x, b + e) - self.surf(x, b - e)
        n = np.cross(dx, db)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        c = self.surf(x, b) - np.stack([x, 0 * x + self.y, self.mid(x)], -1)
        return n * np.where((n * c).sum(-1, keepdims=True) < 0, -1, 1)

    def mid(self, x):
        return np.interp(x, self.X, (self.Z[:, 0] + self.Z[:, -1]) / 2)

    def top(self, x):
        return np.interp(x, self.X, self.Z[:, 0])

    def bottom(self, x):
        return np.interp(x, self.X, self.Z[:, -1])

    def arc(self, x, z):
        """metres along the skin from the top line down to the height z on the side, for an array of x"""
        x = np.atleast_1d(np.asarray(x, float))
        z = np.broadcast_to(np.asarray(z, float), x.shape)
        i, t = self._k(x)
        f = np.linspace(0, 1, self.J + 1)
        out = np.empty(len(x))
        for n, (a, s, q) in enumerate(zip(i, t, z)):
            Z = self.Z[a] * (1 - s) + self.Z[a + 1] * s
            out[n] = np.interp(-q, -np.minimum.accumulate(Z) + np.arange(self.J + 1) * 1e-9, f)
        return out * self.girth(x)

    def half(self, x, z):
        """half width of the body at x and height z"""
        x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(z, float))
        return self.surf(x.ravel(), self.arc(x.ravel(), z.ravel()))[:, 1].reshape(x.shape) - self.y

    def over(self, x, y):
        """points and outward directions on the upper side at x and y (arrays)"""
        x, y = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(y, float))
        i, t = self._k(x)
        f, b = np.linspace(0, 1, self.J + 1), np.empty(len(x))
        for n, (a, s, q) in enumerate(zip(i, t, np.abs(y - self.y))):
            Y = self.Y[a] * (1 - s) + self.Y[a + 1] * s
            m = int(np.argmax(Y))
            b[n] = np.interp(q, np.maximum.accumulate(Y[:m + 1]) + np.arange(m + 1) * 1e-9, f[:m + 1])
        b = b * self.girth(x) * np.where(y < self.y, -1, 1)
        return self.surf(x, b), self.normal(x, b)

    def under(self, x, y):
        """point on the underside at x and y"""
        i, t = self._k(np.array([x], float))
        Y, Z = (M[i[0]] * (1 - t[0]) + M[i[0] + 1] * t[0] for M in (self.Y, self.Z))
        m = int(np.argmax(Y))
        k = np.interp(abs(y - self.y), np.maximum.accumulate(Y[m:][::-1]) + np.arange(len(Y) - m) * 1e-9, np.arange(len(Y) - m))
        return np.array([x, y, np.interp(k, np.arange(len(Y) - m), Z[m:][::-1])])

    def at(self, x, z, side=1):
        """point and outward direction on the side of the body"""
        b = self.arc(x, z) * side
        return self.surf(np.atleast_1d(x), b)[0], self.normal(np.atleast_1d(x), b)[0]

    def mesh(self, sheet, mat, seg=48, nx=70, x0=None, x1=None, extra=(), caps=(True, True), cap=DARK, corner=.5):
        """the skin as a Part with its uv on the sheet; extra: more x where the net needs a line"""
        x0, x1 = self.x0 if x0 is None else x0, self.x1 if x1 is None else x1
        i = np.linspace(np.interp(x0, self.X, np.arange(len(self.X))), np.interp(x1, self.X, np.arange(len(self.X))), nx)
        xs = np.interp(i, np.arange(len(self.X)), self.X)
        for e in extra:
            if x0 < e < x1:
                xs[np.argmin(np.abs(xs[1:-1] - e)) + 1] = e
        xs = np.unique(xs)
        h = seg // 2
        k, t = self._k(xs)
        Y, Z = (M[k] * (1 - t)[:, None] + M[k + 1] * t[:, None] for M in (self.Y, self.Z))
        a = np.unwrap(np.arctan2(np.diff(Z, axis=1), np.diff(Y, axis=1)), axis=1)
        tu = np.concatenate([np.zeros((len(xs), 1)), np.cumsum(np.abs(np.diff(a, axis=1)), 1)], 1)
        tu = np.concatenate([tu, tu[:, -1:]], 1) / np.maximum(tu[:, -1:], 1e-6)
        f = np.linspace(0, 1, self.J + 1)
        M = f * (1 - corner) + tu * corner                      # more points where the outline turns
        fr = np.stack([np.interp(np.linspace(0, 1, h + 1), m + f * 1e-6, f) for m in M])
        fr[:, 0], fr[:, -1] = 0, 1
        g = self.girth(xs)[:, None]
        b = np.concatenate([fr[:, ::-1] * g, -fr[:, 1:] * g], 1)
        P = self.surf(xs[:, None], b)[:, :-1]
        p = grid(P, wrap=True, mat=mat, uv=sheet.uv(np.repeat(xs[:, None], 2 * h + 1, 1), b))
        for on, r, rev in ((caps[0], 0, True), (caps[1], -1, False)):
            if on and np.ptp(P[r], axis=0).max() > .004:
                n = len(P[r])
                p = p + Part(P[r], [tuple(range(n))[::-1] if rev else tuple(range(n))], mat=cap, smooth=False)
        return p


# ================================================================ wings, tails, fins
class Wing:
    """wing, tailplane or fin (upright=True: read z for y). rows: (y, x of the leading edge, chord[, z, twist in degrees]) from root to tip.
    foil: airfoil or (root, tip). smooth: curved outline through the rows (elliptical wings: a few rows are enough, the last chord near 0; egg-shaped fins: first and last chord near 0).
    tip: length over which a straight wing is rounded off, tip_k: 2 round, 4 nearly square, tip_x: chord fraction the edges run to.
    ribs: y of the ribs; sag: metres the cloth sinks between them; scallop: metres the wire trailing edge is drawn in"""

    def __init__(self, rows, foil="2212", tip=.0, tip_k=2.2, tip_x=.42, smooth=False, upright=False, te=.006, ribs=None, sag=0.0, scallop=0.0, y=0.0):
        r = np.array([list(q) + [0, 0][len(q) - 3:] for q in rows], float)
        self.r, self.foil, self.tip, self.tip_k, self.tip_x, self.smooth, self.upright, self.te = r, foil, tip, tip_k, tip_x, smooth, upright, te
        self.ribs, self.sag, self.scallop, self.off = None if ribs is None else np.asarray(ribs, float), sag, scallop, y
        self.y0, self.y1 = r[0, 0], r[-1, 0]
        self.egg = smooth and r[0, 2] < .35 * r[:, 2].max()
        self.way = (lambda s: np.arccos(1 - 2 * s) / 2) if self.egg else np.arcsin
        if smooth:
            q = r.copy()
            q[:, 0] = self.way(np.clip((r[:, 0] - self.y0) / (self.y1 - self.y0), 0, 1))
            self.T = spline_table(q, 400)

    def plan(self, y):
        """leading edge x, chord, z, twist at y"""
        y = np.asarray(y, float)
        if self.smooth:
            a = self.way(np.clip((y - self.y0) / (self.y1 - self.y0), 0, 1))
            le, ch, z, tw = (np.interp(a, self.T[:, 0], self.T[:, k]) for k in range(1, 5))
            z = np.interp(y, self.r[:, 0], self.r[:, 3])
        else:
            le, ch, z, tw = (np.interp(y, self.r[:, 0], self.r[:, k]) for k in range(1, 5))
        if self.tip:
            s = np.clip((y - (self.y1 - self.tip)) / self.tip, 0, 1)
            c2 = ch * np.maximum(1 - s ** self.tip_k, .0004) ** (1 / self.tip_k)
            le, ch = le - self.tip_x * (ch - c2), c2
        if self.scallop and self.ribs is not None:
            ch = ch - self.scallop * self._bay(y) * np.clip(ch, 0, 1)
        return le, ch, z, tw

    def _bay(self, y):
        """0 on a rib, 1 in the middle between two"""
        i = np.interp(y, self.ribs, np.arange(len(self.ribs)))
        return np.where((y <= self.ribs[0]) | (y >= self.ribs[-1]), 0, np.sin(np.pi * (i % 1)) ** 2)

    def surf(self, y, c, up=True):
        """point on the upper (left for a fin) or lower side at chord fraction c"""
        y, c = np.broadcast_arrays(np.asarray(y, float), np.asarray(c, float))
        le, ch, z, tw = self.plan(y)
        fr, ft = (self.foil, self.foil) if isinstance(self.foil, str) else self.foil
        k = 0 if up else 1
        h = foil(fr, c)[k]
        if ft != fr:
            t = np.clip((y - self.y0) / (self.y1 - self.y0), 0, 1)
            h = h * (1 - t) + foil(ft, c)[k] * t
        h = h * ch + (1 if up else -1) * self.te / 2 * c
        if self.sag and self.ribs is not None:
            h = h - (1 if up else -1) * self.sag * self._bay(y) * np.clip((c - .06) / .12, 0, 1) * np.clip((1 - c) / .15, 0, 1)
        a = np.radians(tw)
        d = (c - .25) * ch
        x, v = le - .25 * ch - d * np.cos(a) + h * np.sin(a), z + h * np.cos(a) - d * np.sin(a)
        return np.stack([x, v + self.off, y] if self.upright else [x, y, v], -1)

    def normal(self, y, c, up=True, e=.004):
        a = self.surf(np.minimum(y + e, self.y1), c, up) - self.surf(np.maximum(y - e, self.y0), c, up)
        b = self.surf(y, np.minimum(np.asarray(c) + e, 1), up) - self.surf(y, np.maximum(np.asarray(c) - e, 0), up)
        n = np.cross(a, b)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        s = n[..., 1 if self.upright else 2:][..., :1] * (1 if up else -1)
        return n * np.where(s < 0, -1, 1)

    def frac(self, y, x):
        """chord fraction of the place x at y"""
        le, ch, _, _ = self.plan(y)
        return (le - x) / ch

    def hinge(self, h, y):
        """hinge given as a chord fraction, or as (x at the inner end, x at the outer end, y inner, y outer)"""
        if np.isscalar(h):
            return np.full(np.shape(y), float(h))
        return np.clip(self.frac(y, np.interp(y, (h[2], h[3]), (h[0], h[1]))), 0, 1)

    def stations(self, y0, y1, step):
        s = [y0, y1]
        if self.ribs is not None:
            m = (self.ribs[1:] + self.ribs[:-1]) / 2
            s += [v for v in np.concatenate([self.ribs, m, (self.ribs[1:] + m) / 2, (self.ribs[:-1] + m) / 2] if self.sag else [self.ribs, m]) if y0 + .01 < v < y1 - .01]
        else:
            s += list(np.linspace(y0, y1, max(2, int((y1 - y0) / (min(step, (self.y1 - self.y0) / 16) if self.smooth else step)) + 1))[1:-1])
        s += [v for v in self.r[1:-1, 0] if y0 + .01 < v < y1 - .01] if not self.smooth else []
        L = self.tip or (.3 * (self.y1 - self.y0) if self.smooth else 0)
        if L and y1 > self.y1 - L:                              # closer steps where the outline curves in
            a = self.y1 - L * (1 - np.sin(np.linspace(0, np.pi / 2, 15)))
            s = [v for v in s if v < self.y1 - L or v in (y0, y1)] + [v for v in a if y0 + .004 < v < y1 - .002]
        if self.egg and y0 < self.y0 + L:
            a = self.y0 + L * (1 - np.sin(np.linspace(0, np.pi / 2, 15)))
            s = [v for v in s if v > self.y0 + L or v in (y0, y1)] + [v for v in a if y0 + .002 < v < y1 - .004]
        return np.unique(np.round(s, 6))

    def solid(self, ys, sheets, mats, c0=0.0, c1=1.0, n=17, gap=DARK, ends=(True, True), nose=1.0):
        """closed piece between the chord fractions c0 and c1 (numbers or one per y). sheets, mats: (upper, lower)"""
        ys = np.asarray(ys, float)
        c0, c1 = (np.broadcast_to(np.asarray(q, float), ys.shape)[:, None] for q in (c0, c1))
        front = c0.max() > 1e-6
        t = np.linspace(0, 1, 7 if front else n)
        c = c0 + (c1 - c0) * (t if front else (1 - np.cos(t * np.pi / 2)) ** .92)
        Y = np.repeat(ys[:, None], len(t), 1)
        up, lo = self.surf(Y, c, True), self.surf(Y, c, False)
        rows, C = [up[:, ::-1]], [c[:, ::-1]]
        k = 0
        if front:                                               # rounded front of a control surface
            m, r = (up[:, 0] + lo[:, 0]) / 2, (up[:, 0] - lo[:, 0]) / 2
            f = np.array([1.0, 0, 0]) * np.linalg.norm(r, axis=1)[:, None] * nose
            for a in (45, 90, 135):
                a = math.radians(a)
                rows.append((m + r * math.cos(a) + f * math.sin(a))[:, None])
                C.append(c[:, :1])
                k += 1
            rows.append(lo)
            C.append(c)
        else:
            rows.append(lo[:, 1:])
            C.append(c[:, 1:])
        P, C = np.concatenate(rows, 1), np.concatenate(C, 1)
        m = P.shape[1]
        X = P[..., 0]
        uv = sheets[0].uv(np.repeat(ys[:, None], m + 1, 1), np.concatenate([X, X[:, :1]], 1))
        p = grid(P, wrap=True, uv=uv, mat=mats[0], flip=self.upright)
        j = np.tile(np.arange(m), len(ys) - 1)
        top = len(t) - 1
        p.mats = [mats[0], mats[1], gap]
        p.mi = np.where(j < top + (2 if front else 0), 0, 1)
        if (c1 < .999).any():
            p.mi[j == m - 1] = 2
        for on, r, rev in ((ends[0], 0, True), (ends[1], -1, False)):
            if on:
                o = np.arange(m)[::-1] if rev != self.upright else np.arange(m)
                q = Part(P[r][o], [tuple(range(m))], mat=mats[0], smooth=False)
                q.uv = sheets[0].uv(np.full(m, ys[r]), P[r][o][:, 0])[q.lv]
                p = p + q
        return p


class Skin:
    """one painted surface of the plane: its sheet and where things lie on it. u = metres along (x of a body, y of a wing, z of a fin); f = 0..1 across (0 top or leading edge, 1 belly or trailing edge)"""

    def __init__(self, key, geo, side, res, up=True, seed=0):
        self.key, self.geo, self.side, self.up = key, geo, side, up
        s = 1 if side != "r" else -1
        if isinstance(geo, Hull):
            m = .01
            self.sheet = Sheet(key, (geo.x0 - m, geo.x1 + m), (-geo.gmax - m, geo.gmax + m), res, seed, lambda A, B: (A, B))
            self.role = "hull"
        else:
            y = np.linspace(geo.y0, geo.y1, 200)
            le, ch, _, _ = geo.plan(y)
            self.sheet = Sheet(key, (geo.y0 - .02, geo.y1 + .02), ((le - ch).min() - .03, le.max() + .03), res, seed, (lambda A, B: (B, A)) if geo.upright else (lambda A, B: (B, A * s)))
            self.role = "fin" if geo.upright else "top" if up else "under"
        self.do = {}                                            # stage -> list of functions, see Plane.done

    def pt(self, u, f, s=1):
        """natural place -> metres on the sheet (a, b)"""
        u, f = np.broadcast_arrays(np.asarray(u, float), np.asarray(f, float))
        if self.role == "hull":
            return np.stack([u, f * self.geo.girth(u) * s], -1)
        le, ch, _, _ = self.geo.plan(u)
        return np.stack([u, le - f * ch], -1)

    def space(self, a, b):
        """metres on the sheet -> points in space and outward directions (left half for wings)"""
        g = self.geo
        if self.role == "hull":
            return g.surf(a, b), g.normal(a, b)
        c = np.clip(g.frac(a, b), 0, 1)
        return g.surf(a, c, self.up), g.normal(a, c, self.up)

    def nat(self, win=None):
        """natural place (u, f) of every dot"""
        A, B = self.sheet.axes(win)
        if self.role == "hull":
            return A, np.abs(B) / np.interp(A[0], self.geo.X, self.geo.G)[None].astype(np.float32)
        le, ch, _, _ = self.geo.plan(A[0])
        return A, ((le - ch * 0)[None] - B).astype(np.float32) / np.maximum(ch, .02)[None].astype(np.float32)

    def run(self, u0, f0, u1, f1, s=1, n=24):
        """a line between two natural places"""
        t = np.linspace(0, 1, n)
        return self.pt(u0 + (u1 - u0) * t, f0 + (f1 - f0) * t, s)

    def sides(self):
        return (1, -1) if self.role == "hull" else (1,)

    def spot(self, side, size, w, x=None, y=None, z=None, c=None, b=None, turn=0.0):
        """axes (to the right, up) in metres round a place, as somebody sees it who looks at that side; plus the window"""
        sh, r = self.sheet, max(size, size * w) * .75
        if self.role == "hull":
            s = 1 if side == "l" else -1
            bc = abs(b) if b is not None else float(self.geo.arc(x, z)[0])
            win = sh.win(x - r, x + r, s * (bc - r * 1.3), s * (bc + r * 1.3))
            if win is None:
                return None
            A, B = sh.axes(win)
            line = np.full(A.shape[1], bc) if b is not None else self.geo.arc(A[0], z)
            U, V = (x - A) * s, line[None] - B * s
        else:
            u = z if self.role == "fin" else y
            if x is None:
                le, ch, _, _ = self.geo.plan(u)
                x = float(le - (.5 if c is None else c) * ch)
            win = sh.win(u - r, u + r, x - r, x + r)
            if win is None:
                return None
            A, B = sh.axes(win)
            if self.role == "fin":
                U, V = (x - B) * (1 if self.side == "l" else -1), A - u
            else:
                U, V = (u - A) * (1 if (self.side == "l") == self.up else -1), B - x
        U, V = np.broadcast_arrays(U, V)
        if turn:
            q, k = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            U, V = U * q + V * k, V * q - U * k
        return U, V, win


# ================================================================ pieces (metres, along +x, made round the origin)
def strip(P, N, w=.025, t=.007, sink=.004, mat="paint #5b6165", closed=False):
    """flat bar w wide lying on a surface along the points P with outward directions N: canopy frames, straps, bands"""
    P, N = np.asarray(P, float), np.broadcast_to(np.asarray(N, float), np.shape(P))
    o = [(-w / 2, -sink), (w / 2, -sink), (w / 2, t * .55), (w * .36, t), (-w * .36, t), (-w / 2, t * .55)]
    return sweep(P, o, mat, up=N, closed=closed)


def outward(p, c):
    """turns the faces of a single skin away from the point c"""
    t, _ = p.tris()
    a, b, d = (p.v[p.lv[t[:, i]]] for i in range(3))
    return p if (np.cross(b - a, d - a) * ((a + b + d) / 3 - np.asarray(c, float))).sum() > 0 else p.flip()


def glaze(P, rows=(0, -1), cols=(0, -1), w=.03, t=.009, frame="paint #5b6165 wear=.3 dirt=.2 streak=0", glass=None, inside=None, sink=.006):
    """glass over a grid of points (rows, columns, 3) with frame bars along some rows and columns. inside: a point within"""
    P = np.asarray(P, float)
    c = P.reshape(-1, 3).mean(0) - (0, 0, .4) if inside is None else np.asarray(inside, float)
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    l = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(l < 1e-9, P - c, N / np.maximum(l, 1e-12))
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
    N = N * np.where(((P - c) * N).sum(-1, keepdims=True) < 0, -1, 1)
    out = [outward(grid(P, mat=glass or GLASS), c)]
    for q, n in [(P[r], N[r]) for r in rows] + [(P[:, k], N[:, k]) for k in cols]:
        k = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-4]
        if k.sum() > 1:
            out.append(strip(q[k], n[k], w, t, sink, frame))
    return join(out)


def hood(h, sill, x0, x1, hoops=(), bars=(), n=26, nb=25, ends=(True, True), edge=True, **kw):
    """the part of a Hull above the sill as glass. sill: height or [(x, z), ...]; hoops: x of the frames; bars: places of lengthwise bars, 0 top .. 1 sill, both sides"""
    s = (lambda x: np.full(np.shape(x), float(sill))) if np.isscalar(sill) else (lambda x: np.interp(x, *np.array(sorted(sill)).T))
    xs = np.unique(np.r_[np.linspace(x0, x1, n), [q for q in hoops]])
    fr = np.unique(np.round(np.r_[np.linspace(-1, 1, nb), bars, [-b for b in bars]], 5))
    b = h.arc(xs, s(xs))[:, None] * fr[None]
    P = h.surf(xs[:, None], b)
    rows = ([0] if ends[0] else []) + ([len(xs) - 1] if ends[1] else []) + [int(np.argmin(np.abs(xs - q))) for q in hoops]
    cols = ([0, len(fr) - 1] if edge else []) + [int(np.argmin(np.abs(fr - q))) for v in bars for q in {v, -v}]
    m = np.array([(x0 + x1) / 2, h.y, float(s((x0 + x1) / 2)) - .1])
    return glaze(P, sorted(set(rows)), sorted(set(cols)), inside=m, **kw)


def windscreen(front, side, arch, corner, sill=None, n=9, m=7, mid=5, **kw):
    """screen with a flat front pane. front: (x, half width, z) of its lower edge; side: points from there back to the foot of the rear arch (left half);
    arch: (Hull, x) or points from the top middle down to the foot; corner: half width of the front pane at the top; sill: height of the foot"""
    if isinstance(arch[0], Hull):
        h, x = arch
        b1 = float(h.arc(x, sill)[0])
        A = h.surf(np.full(200, float(x)), np.linspace(0, b1, 200))
    else:
        A = path(arch, 200)
    i = int(np.argmin(np.abs(A[:, 1] - corner)[:140]))
    x, w, z = front
    L = path([(x, w, z)] + [tuple(p) for p in side], n) if len(side) > 1 else path([(x, w, z), tuple(side[0])], n)
    U = path(A[i:], n)
    k = np.linspace(0, 1, m)[:, None, None]
    S = L[None] * (1 - k) + U[None] * k
    F = np.stack([np.linspace(w, -w, mid) * 0 + x, np.linspace(w, -w, mid), np.full(mid, z)], 1)
    T = np.concatenate([A[:i + 1][::-1], A[1:i + 1] * (1, -1, 1)])
    T = path(T, mid)
    c = np.array([A[-1, 0], 0, z - .1])
    s = glaze(S, (0, -1), (0,), inside=c, **kw)
    return s + s.mirror("y") + glaze(F[None] * (1 - k[[0, -1]]) + T[None] * k[[0, -1]], (0, -1), (), inside=c, **kw)


def panes(polys, inside, w=.03, t=.009, frame="paint #5b6165 wear=.3 dirt=.2 streak=0", glass=None, sink=.006, both=False):
    """flat panes with a bar along every edge. polys: lists of corners (x, y, z); inside: a point within; both: also mirrored"""
    polys = [np.asarray(p, float) for p in polys] + ([np.asarray(p, float) * (1, -1, 1) for p in polys] if both else [])
    out, E = [], {}
    c = np.asarray(inside, float)
    for p in polys:
        n = np.cross(p[1] - p[0], p[-1] - p[0])
        n = n / np.linalg.norm(n)
        n = n if (p.mean(0) - c) @ n > 0 else -n
        out.append(outward(Part(p, [tuple(range(len(p)))], mat=glass or GLASS, smooth=False), c))
        for a, b in zip(p, np.roll(p, -1, 0)):
            k = tuple(sorted((tuple(np.round(a, 3) + 0.0), tuple(np.round(b, 3) + 0.0))))
            E.setdefault(k, []).append(n)
    for (a, b), n in E.items():
        if a != b:
            out.append(strip([a, b], np.mean(n, 0) / np.linalg.norm(np.mean(n, 0)), w, t, sink, frame))
    return join(out)


def scoop(l=1.0, w=.5, h=.18, top=.05, square=4, narrow=.88, boat=.45, lip=.012, core=.12, flap=.2, open=.35, color="#5b6165", seg=32, inside="paint #7d8b6b wear=.2 dirt=.4 streak=0"):
    """air scoop or radiator hanging under a surface: mouth at x = 0, upper side at z = 0 (top: how far it reaches into the surface), runs back along -x.
    core: depth of the honeycomb in the mouth (0: open duct); boat: depth at the rear as a part of h; flap: length of the outlet flap, open: how far it hangs"""
    m = "paint %s wear=.35 dirt=.4 streak=0" % color
    S = []
    for x, a, d in ((0, .96, .94), (-.05 * l, 1, 1), (-.3 * l, 1, 1.02), (-.6 * l, .98, .96), (-.82 * l, (1 + narrow) / 2, (1 + boat) / 2 * .98), (-l, narrow, boat)):
        S.append((x, w / 2 * a, h * d))
    T = spline_table(np.array(S[::-1]), 16)[::-1]
    o = ring(seg, 1.0, k=square, a0=-np.pi / 2)
    P = np.stack([np.stack([0 * o[:, 0] + x, o[:, 0] * a, (o[:, 1] - 1) / 2 * (d + top) + top], 1) for x, a, d in T])
    c = P.reshape(-1, 3).mean(0)
    out = [outward(grid(P, wrap=True, mat=m), c), outward(rim(P[0], lip, core or .35, m, inside, end=False), (.5, 0, P[0, :, 2].mean()))]
    e = P[0].copy()
    q = e.mean(0)
    e = q + (e - q) * (1 - 2 * lip / np.ptp(e[:, 1:], axis=0).max())
    e[:, 0] = -(core or .35) + .01
    f = Part(e, [tuple(range(seg))], mat="honeycomb" if core else DARK, smooth=False)
    f.uv = f.v[f.lv][:, 1:] * 5.4
    out.append(outward(f, (-9, 0, q[2])))
    b = Part(P[-1], [tuple(range(seg))], mat=DARK, smooth=False)
    out.append(outward(b, (0, 0, P[-1, :, 2].mean())))
    if flap:
        z = P[-1][:, 2].min()
        a = math.atan(open)
        out.append(box(flap, w * narrow * .96, .012, m, .003).move(-flap / 2, 0, 0).rot("y", -math.degrees(a)).move(-l + .02, 0, z + .008))
        for s in (-1, 1):
            out.append(tube([(-l, s * w * .2, z + .05), (-l - flap * .55, s * w * .2, z - flap * .45 * math.sin(a))], .007, 6, "steel"))
    return join(out)


def strut(a, b, chord=.10, thick=.35, mat="ash #a5713c", ends="steel wear=.4", up=None, socket=.06):
    """streamlined strut between two points; up: direction its flat side looks to (default: stands along the air)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    x = np.cos(t)
    o = np.stack([.5 * thick * np.sin(t) * (1 - .35 * -x) * .9, .5 * x], 1) * chord
    n = 9
    s = np.linspace(0, 1, n)[:, None]
    P = a + (b - a) * s
    f = np.array([1.0, 0, 0]) if up is None else np.asarray(up, float)
    d = (b - a) / np.linalg.norm(b - a)
    k = 1 - .30 * np.abs(2 * s - 1) ** 3
    out = [sweep(P, o, mat, up=f - d * (f @ d), scale=k)]
    if ends:
        L = np.linalg.norm(b - a)
        for p, q in ((a, b), (b, a)):
            e = p + (q - p) / L * socket
            out.append(sweep(np.stack([p, e]), o * .76, ends, up=f - d * (f @ d)))
    return join(out)


def wire(a, b, r=.0035, mat="steel #9aa0a4 rough=.35", turnbuckle=True, flat=True):
    """bracing wire (streamlined) with its adjusters"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    f = np.array([1.0, 0, 0])
    f = f - d * (f @ d) if abs(d[0]) < .95 else np.array([0, 0, 1.0])
    out = [sweep(np.stack([a, b]), ring(6, 1.0) * ((r * .55, r * 1.35) if flat else (r, r)), mat, up=f)]
    if turnbuckle:
        P = np.stack([a + d * q for q in (.05, .06, .085, .11, .12)])
        out.append(tube(P, np.array([.6, 1, 1.15, 1, .6]) * r * 2.0, 8, "brass wear=.3"))
        P = np.stack([b - d * q for q in (.05, .06, .09)])
        out.append(tube(P, r * 1.7, 6, "steel"))
    return join(out)


def pontoon(l=6.0, w=.78, h=.62, step=.52, color="#8d979c", bow=.5, wheels=0):
    """float: bow at x = 0, deck about z = 0, with keel, chines and step. step: where it lies (part of the length)"""
    m = "paint %s wear=.35 dirt=.45 streak=.3" % color
    T = spline_table(np.array([(0, .02, -.10, -.06, -.02), (.04, .28, -.36, -.16, .02), (.12, .62, -.68, -.36, .05), (.25, .92, -.92, -.62, .05), (.45, 1, -1, -.72, .04), (.70, .86, -.86, -.62, .02), (.88, .50, -.56, -.42, -.02), (1, .06, -.24, -.20, -.10)]), 41)
    P = []
    for s, a, k, c, d in T:
        if s > step:
            k, c = k + .16 * min(1, (s - step) / .012), c + .10 * min(1, (s - step) / .012)
        x, y, k, c, d = -s * l, a * w / 2, k * h, c * h, d * h
        e = d - .10 * h * a
        o = [(0, k), (y * .5, k * .56 + c * .44 - .012), (y * .94, c - .004), (y, c + .008), (y * 1.0, (c + e) / 2), (y * .985, e - .03), (y * .90, e), (y * .5, d - .02 * h), (0, d)]
        P.append([(x, p, q) for p, q in o] + [(x, -p, q) for p, q in o[1:-1][::-1]])
    p = outward(grid(np.array(P), wrap=True, mat=m), (-l * .4, 0, -.3 * h))
    p = p.through(("EDGE_SPLIT", dict(split_angle=math.radians(34))))
    out = [p]
    for s in (.2, .34, .62, .78):                               # hatches and cleats
        z = np.interp(s, T[:, 0], T[:, 4]) * h
        out += [cyl(.055, .016, 16, m, "z", .004).move(-s * l, 0, z - .004), box(.07, .012, .02, "steel", .004).move(-s * l + .22, 0, z + .012)]
    out.append(strip(np.array([(-s * l, 0, np.interp(s, T[:, 0], T[:, 2] + .16 * (T[:, 0] > step)) * h) for s in np.linspace(.08, step - .02, 12)]), (0, 0, -1), .02, .012, .004, "steel"))
    return join(out)


def spat(d=.6, w=.18, l=1.15, h=None, color="#5b6165"):
    """streamlined wheel cover, wheel axle at the origin; the wheel looks out of it below"""
    h = h or d * .92
    m = "paint %s wear=.3 dirt=.3 streak=0" % color
    f = l * .36
    b = Hull([(-l + f, .012, -.06, .02), (-l * .45 + f, w * .36, -h * .26, h * .34), (-l * .2 + f, w * .60, -h * .33, h * .54), (0, w * .72, -h * .30, h * .60), (f * .6, w * .66, -h * .26, h * .46), (f, .02, -.05, .06)])

    class S:                                                    # plain uv
        uv = staticmethod(lambda a, b: np.stack([a, b], -1))
    p = b.mesh(S, m, 32, 34)
    return p.cut(cyl(d / 2 + .02, w * 1.12, 32, DARK, "y").move(0, -w * .56, 0))


def mast(h=.6, chord=.09, lean=8, mat="paint #5b6165 wear=.3", up=1):
    """aerial mast on the origin"""
    t = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    o = np.stack([.17 * np.sin(t), .5 * np.cos(t)], 1) * chord
    s = np.linspace(0, 1, 8)
    P = np.stack([-math.tan(math.radians(lean)) * h * s, 0 * s, up * h * s], 1)
    return sweep(P, o, mat, up=(1, 0, 0), scale=1 - .5 * s) + lathe([(chord * .75, -.004), (chord * .7, .006), (chord * .4, .012)], 16, mat).scale((1, .6, up)) + ball(.012, "steel", 8).move(*P[-1])


def pitot(l=.28, drop=.16, mat="alu rough=.4"):
    """air speed tube below a wing: foot at the origin"""
    return join([sweep(np.array([(0, 0, .02), (0, 0, -drop)]), ring(10) * (.007, .020), mat, up=(1, 0, 0)), spin([(-.05, .0), (-.05, .012), (l - .09, .012), (l - .08, .008), (l, .007), (l + .001, .004)], 12, mat).move(-.02, 0, -drop)])


def lamp(r=.03, l=.09, color="#8e1a16"):
    """position light, looks to +y"""
    return ball(1, "glass %s" % color, 16, (l / 2, r, r))


def prism(outline, lo, hi, mat=DARK, axis="z", round=0.0):
    """straight block over an outline, to cut holes: axis z outline (x, y), axis y outline (x, z), axis x outline (y, z). round: radius of its corners"""
    o = np.asarray(outline, float)
    if round:
        q = []
        for i in range(len(o)):
            a, b = o[i - 1] - o[i], o[(i + 1) % len(o)] - o[i]
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            r = min(round, la * .48, lb * .48)
            t = np.linspace(0, 1, 6)[:, None]
            q.append((1 - t) ** 2 * (o[i] + a / la * r) + 2 * t * (1 - t) * o[i] + t * t * (o[i] + b / lb * r))
        o = np.concatenate(q)
    p = plate(o, hi - lo, mat, plane="xy", center=False).move(0, 0, lo)
    if axis == "y":
        p = p.xf(np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float))
    elif axis == "x":
        p = p.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))
    return p


def pipe(P, r=.03, wall=.003, depth=.1, flat=None, seg=14, mat="steel #6b5a4c rough=.6", inside=DARK, up=(0, 0, 1)):
    """open pipe along points. r: radius, or one per point; flat: (width factor, height factor) per point, e.g. for fishtail ends"""
    P = np.asarray(P, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    f = np.ones((len(P), 2)) if flat is None else np.asarray(flat, float)
    s = r[:, None] * f
    out = sweep(P, ring(seg), mat, up=up, scale=s, caps=False)
    T, S, N = frames(P, up)
    k = max(2, int(np.searchsorted(-np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)[::-1])[::-1], -depth)))
    k = min(k, len(P) - 2)
    q = ring(seg)
    e = P[-1] + S[-1] * (q[:, :1] * s[-1, 0]) + N[-1] * (q[:, 1:] * s[-1, 1])
    i = P[-1] + S[-1] * (q[:, :1] * (s[-1, 0] - wall)) + N[-1] * (q[:, 1:] * (s[-1, 1] - wall))
    lip = grid(np.stack([e, e * .5 + i * .5 + T[-1] * wall * .5, i]), wrap=True, mat=mat)
    inn = sweep(P[k:][::-1], ring(seg), inside, up=up, scale=np.maximum(s[k:][::-1] - wall, .001), caps=False)
    c = P[k] + S[k] * q[:, :1] * s[k, 0] + N[k] * q[:, 1:] * s[k, 1]
    return out + lip + inn.flip().flip() + Part(c, [tuple(range(seg))], mat=inside, smooth=False)


def rim(outline, r=.02, depth=.3, mat="paint #5b6165", inside=DARK, back=True, taper=1.0, steps=7, end=True):
    """rounded lip round an opening and the duct behind it. outline: points (n, 3) of the mouth in order round it, seen from the front; back: the duct runs towards -x"""
    O = np.asarray(outline, float)
    d = np.roll(O, -1, 0) - np.roll(O, 1, 0)
    n = np.cross(d, (1.0, 0, 0))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if ((O - O.mean(0)) * n).sum() > 0:
        n = -n                                                  # n points inwards
    s = 1 if back else -1
    a = np.linspace(0, np.pi, steps)
    R = np.stack([O + n * r * (1 - math.cos(t)) + np.array([s * r * 1.3 * math.sin(t), 0, 0]) for t in a])
    lip = grid(R, wrap=True, mat=mat)
    k = np.linspace(0, 1, 5)
    c = R[-1].mean(0)
    D = np.stack([c + (R[-1] - c) * (1 + (taper - 1) * t) - (s * depth * t, 0, 0) for t in k])
    p = lip + grid(D, wrap=True, mat=inside)
    c = p.centers() - np.array([0, *O.mean(0)[1:]])
    if end:
        p = p + Part(D[-1], [tuple(range(len(O)))], mat=inside, smooth=False)
    m = len(O)
    f = np.cross(R[1, 1] - R[1, 0], R[2, 0] - R[1, 0])         # faces must look forward on the lip
    return p if f @ np.array([s, 0, 0]) > 0 else p.flip()


def spin(profile, seg=36, mat="paint #5b6165"):
    """turned part along x: [(x, radius), ...] from the back to the front"""
    return lathe([(r, x) for x, r in profile], seg, mat, "x")


def fins(r, l, n=12, gap=.55, seg=18, mat="castiron", r0=None):
    """cooling fins of a cylinder along z from 0 to l"""
    r0 = r0 or r * .8
    p = [(r0, 0)]
    for i in range(n):
        a, b = l * (i + .5 * gap) / n, l * (i + 1 - .5 * gap) / n
        p += [(r0, a), (r, a + .001), (r, b - .001), (r0, b)]
    return lathe(p + [(r0, l), (0, l)], seg, mat)


GLASS = "canopy glass"


def _glass(name, tint=(.90, .94, .93), dust=.012):
    """thin pane: clear, with reflections that grow towards the edge"""
    n = mat.Net(name)
    f = n.put("ShaderNodeLayerWeight", None, 1, Blend=.5)
    k = n.math("ADD", n.math("MULTIPLY", n.math("POWER", f, 4.0), .85), .05)
    tr, gl = n.put("ShaderNodeBsdfTransparent", Color=tint), n.put("ShaderNodeBsdfGlossy", Color=(1, 1, 1), Roughness=.09)
    a = n.put("ShaderNodeMixShader", i0=k, i1=tr, i2=gl)
    d = n.put("ShaderNodeBsdfDiffuse", Color=(.6, .6, .56))
    n.t.links.new(n.put("ShaderNodeMixShader", i0=n.math("MULTIPLY", n.ramp(n.noise(3, 5, .7), .35, .8), dust * 2), i1=a, i2=d), n.out.inputs[0])
    return n.m


def _comb(name):
    """face of a radiator: small hexagonal tubes"""
    n = mat.Net(name)
    e = n.voronoi(16, n.uv(1.0), "DISTANCE_TO_EDGE", rand=.12)
    k = n.ramp(e, .05, .16)
    return n.finish(n.mix(k, mat.rgb("#8a6b45"), mat.rgb("#120f0c")), n.math("ADD", .35, n.math("MULTIPLY", k, .5)), n.math("SUBTRACT", .9, n.math("MULTIPLY", k, .9)), n.bump(k, -.6, .03))


def _laminate(name, a="#7a4526", b="#4a2815"):
    """varnished propeller of glued layers across x"""
    n = mat.Net(name)
    x = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.attr("rest"))
    w = n.math("FRACT", n.math("MULTIPLY", x, 4.2))
    g = n.noise(9, 5, .7, vec=n.rest((2.5, 1, .15)))
    c = n.mix(n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", w, .5)), .22, .28), mat.rgb(a), mat.rgb(b))
    c = n.mix(n.math("MULTIPLY", n.ramp(g, .4, .7), .45), c, mat.rgb("#2a150a"))
    return n.finish(c, .28, 0, n.bump(g, .08, .01), Coat_Weight=.6, Coat_Roughness=.12)


mat.define(GLASS, _glass)
mat.define("honeycomb", _comb)
mat.define("laminate", _laminate)

BLADES = dict(                                                  # (part of the radius, part of the greatest chord)
    needle=[(.10, .42), (.2, .56), (.35, .84), (.52, 1), (.7, .94), (.85, .70), (.95, .40), (1, .06)], paddle=[(.10, .42), (.2, .62), (.35, .9), (.5, 1), (.75, .99), (.9, .84), (.97, .56), (1, .10)],
    rotol=[(.12, .46), (.22, .66), (.36, .92), (.5, 1), (.68, .93), (.84, .72), (.95, .43), (1, .06)], german=[(.12, .46), (.24, .82), (.38, 1), (.58, .93), (.78, .72), (.93, .46), (1, .10)],
    wood=[(.05, .62), (.12, .60), (.28, .82), (.48, 1), (.68, .96), (.85, .76), (.95, .48), (1, .12)])


def blade(R, chord=.13, shape="rotol", pitch=1.35, root=.1, turn=1, mat="paint #181918 rough=.55 wear=.35 dirt=.2 streak=0", tip="paint #c39a32 wear=.3 dirt=.2 streak=0", tips=.1, n=24, thick=1.0, back=None, seg=18):
    """one blade along +z, the air goes back along -x. chord: greatest width against the radius; pitch: advance in diameters; turn -1: left-handed; tips: metres of coloured tip"""
    T = np.array(BLADES[shape] if isinstance(shape, str) else shape, float)
    r = np.concatenate([np.linspace(max(root, T[0, 0]), .9, n - 7), .9 + .1 * np.sin(np.linspace(0, np.pi / 2, 8))[1:]])
    c = spline_table(T, 200)
    c = np.interp(r, c[:, 0], c[:, 1]) * chord * R
    tc = np.interp(r, [.1, .2, .3, .5, .75, 1], [.95, .62, .30, .16, .10, .07]) * thick
    wood = shape == "wood"
    if wood:
        tc = np.interp(r, [.05, .15, .3, .5, .75, 1], [.60, .42, .24, .15, .11, .09]) * thick
    be = np.arctan2(pitch * 2 * R, 2 * np.pi * r * R)
    be = np.minimum(be, math.radians(66 if not wood else 48))
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    u = np.cos(t)                                               # 1 = leading edge
    rd = np.clip((tc - .3) / .5, 0, 1)[:, None] if not wood else np.clip((.10 - r) / .06, 0, .6)[:, None]
    fo = np.where(np.sin(t) > 0, .74 * np.abs(np.sin(t)) ** .85 * (1 + .28 * u), -.26 * np.abs(np.sin(t)) ** .7)
    h = (fo * (1 - rd) + .5 * np.sin(t) * rd) * (c * tc)[:, None]
    w = u[None] * .5 * c[:, None] + .10 * c[:, None] * (1 - rd)
    L = np.stack([np.sin(be), -np.cos(be) * turn, 0 * be], 1)   # towards the leading edge
    N = np.stack([np.cos(be), np.sin(be) * turn, 0 * be], 1)    # towards the front
    P = L[:, None] * w[..., None] + N[:, None] * h[..., None]
    P[..., 2] += (r * R)[:, None]
    p = grid(P, wrap=True, mat=mat, caps=True)
    if turn > 0:
        p = p.flip()
    if tips:
        p = p.mat(tip, p.centers()[:, 2] > R - tips)
    return p


def propeller(d=3.0, blades=3, spinner=None, color="#5b6165", shape="rotol", chord=.13, pitch=1.35, turn=1, hub="auto", angle=0.0, mat=None, tip="paint #c39a32 wear=.3 dirt=.2 streak=0", tips=.1, back=None, fine=1.0):
    """whole propeller, blades in the plane x = 0. spinner: (diameter, length in front of the blades, length behind[, pointedness .5 round .. 1 sharp]) or None;
    hub: 'wood' boss with bolts, 'metal' variable-pitch hub, 'cap' small dome; back: colour of the rear side of the blades"""
    R = d / 2
    wood = shape == "wood"
    m = mat or ("laminate" if wood else "paint #181918 rough=.55 wear=.35 dirt=.2 streak=0")
    few = fine < .8
    b = blade(R, chord, shape, pitch, .05 if wood else .1, turn, m, tip, 0 if wood else tips, n=16 if few else 24, seg=12 if few else 18)
    out = [b.rot("x", angle + 360 * k / blades) for k in range(blades)]
    hub = ("wood" if wood else "metal" if not spinner else None) if hub == "auto" else hub
    if hub == "wood":
        out.append(spin([(-.075, 0), (-.075, .095), (-.07, .10), (.07, .10), (.075, .095), (.075, 0)], 28, m))
        out.append(spin([(.074, .088), (.082, .088), (.084, .085), (.084, .03), (.105, .03), (.108, .026), (.108, 0)], 28, "steel wear=.5"))
        a = np.arange(8) * np.pi / 4
        out += [cyl(.0085, .02, 6, "steel", "x", .002).move(.08, .066 * math.cos(t), .066 * math.sin(t)) for t in a]
    elif hub == "metal":
        k = d / 3.0
        out.append(spin([(-.10 * k, 0), (-.10 * k, .085 * k), (.02 * k, .095 * k), (.09 * k, .085 * k), (.11 * k, .07 * k), (.13 * k, .066 * k), (.21 * k, .064 * k), (.245 * k, .05 * k), (.26 * k, .02 * k), (.262 * k, 0)], 24, "alu rough=.42"))
        for i in range(blades):
            c = lathe([(.066 * k, .05 * k), (.072 * k, .06 * k), (.074 * k, .15 * k), (.06 * k, .165 * k), (.055 * k, .2 * k), (.048 * k, .21 * k)], 18, "alu rough=.45")
            c = c + box(.035 * k, .035 * k, .09 * k, "steel", .006 * k).move(-.055 * k, .07 * k, .11 * k)
            out.append(c.rot("x", angle + 360 * i / blades))
    elif hub == "cap":
        out.append(spin([(-.08, .09), (.05, .09), (.10, .07), (.12, .03), (.123, 0)], 24, "alu"))
    if spinner:
        D, f, bk = spinner[:3]
        e = spinner[3] if len(spinner) > 3 else .75
        s = np.linspace(0, 1, 10 if few else 18) ** 1.7
        L = f + bk
        pr = [(f - L * q, D / 2 * max(q * (2 - q), 0) ** e) for q in s][::-1]
        pm = "paint %s wear=.25 dirt=.25 streak=0" % color
        out.append(spin(pr, 28 if few else 40, pm))
        out.append(spin([(-bk - .012, 0), (-bk - .012, D / 2 * .96), (-bk - .004, D / 2 * .965), (-bk - .002, D / 2 * .995)], 40, DARK))
        rx = lambda x: D / 2 * np.clip((f - x) / L * (2 - (f - x) / L), 0, 1) ** e
        a = np.linspace(0, 2 * np.pi, 14 if few else 24, endpoint=False)
        g = []
        for q, up in ((1.0, -.004), (.98, .005), (.90, .006), (.86, -.006), (0, -.006)):   # the holes the blades come out of
            x, y = .058 * R * q * np.cos(a) * 1.15, .058 * R * q * np.sin(a)
            g.append(np.stack([x, y, np.sqrt(np.maximum(rx(x) ** 2 - y ** 2, 0)) + up], 1))
        h = grid(np.stack(g), wrap=True, mat="paint #23241f rough=.6 wear=.3 streak=0")
        h = h if (h.normals()[len(a):2 * len(a), 2]).mean() > 0 else h.flip()
        out += [h.rot("x", angle + 360 * i / blades) for i in range(blades)]
    return join(out)


BURNT = "steel #5f564e rough=.55 tarnish=.45 wear=.3"


def stub(l=.17, r=.027, out=.075, kind="fishtail", mat=None, wall=.003, seg=16):
    """one exhaust stub on the left side: leaves the cowling along +y and bends back. kind: fishtail, round, flame (shroud)"""
    P = path([(0, -.03, .0), (-.008, out * .45, 0), (-l * .30, out * .86, -.002), (-l, out * 1.15, -.012)], max(6, seg * 3 // 4))
    mat = mat or BURNT
    if kind == "fishtail":
        t = np.linspace(0, 1, len(P))
        return pipe(P, r, wall, l * .4, np.stack([1 - .62 * t ** 2, 1 + .85 * t ** 2.2], 1), seg, mat)
    return pipe(P, r, wall, l * .4, None, seg, mat)


def radial(r=.62, n=9, rows=1, depth=.42, mat="castiron", case="paint #5a6066 wear=.3", seg=14, nfin=11, rods=True, ring_=True):
    """air-cooled star engine, r = radius over the cylinder heads, front at x = 0"""
    out = [spin([(-depth, 0), (-depth, .36 * r), (-.06, .40 * r), (0, .34 * r), (.03, .30 * r), (.05, .20 * r), (.16, .15 * r), (.18, .10 * r), (.18, 0)], 32, case)]
    out.append(rivets([(.022, .315 * r * math.cos(a), .315 * r * math.sin(a)) for a in np.arange(n * 2) * np.pi / n], .009, "steel", [(1, 0, 0)] * (2 * n)))
    rc, h = min(.155 * r * 9 / n * 1.02, .17 * r), r
    for q in range(rows):
        x = -.10 - q * depth * .52
        c = lathe([(rc * .72, .34 * h), (rc * .72, .42 * h)], seg, "steel")
        c = c + fins(rc * .92, .27 * h, nfin, .5, seg, mat).move(0, 0, .42 * h) + fins(rc * 1.08, .20 * h, 6, .5, seg, "alu rough=.55 tarnish=.5").move(0, 0, .69 * h)
        c = c + ball(rc * .95, "alu rough=.55 tarnish=.5", 14, (1, 1, .55)).move(0, 0, .89 * h)
        for s in (-1, 1):                                       # rocker boxes, plugs, push rods
            c = c + box(.09 * r, .075 * r, .10 * r, "alu rough=.45", .012 * r).rot("x", -s * 24).move(.02 * r, s * rc * .62, .955 * h)
            c = c + cyl(.011, .05, 8, "steel").rot("y", 70).move(.05 * r, s * rc * .25, .84 * h)
            if rods and q == 0:
                c = c + tube([(.055 * r, s * rc * .30, .36 * h), (.075 * r, s * rc * .62, .93 * h)], .011 * r / .62 + .003, 8, "paint #1d1d1d wear=.2")
        out += [c.move(x, 0, 0).rot("x", 360 * (i + .5 * q) / n) for i in range(n)]
    if ring_:
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        out.append(tube(np.stack([0 * a + .02, .47 * r * np.cos(a), .47 * r * np.sin(a)], 1), .013, 8, "brass wear=.2", closed=True))
        for i in range(n):
            a = 2 * np.pi * i / n + np.pi / 2
            for s in (-.5, .5):
                b = a + s * .9 * np.pi / n
                out.append(tube(path([(.02, .47 * r * math.cos(b), .47 * r * math.sin(b)), (.045, .62 * r * math.cos(b), .62 * r * math.sin(b)), (.03, .83 * r * math.cos(a + s * .15), .83 * r * math.sin(a + s * .15))], 6), .006, 6, "leather #2a2320"))
    return join(out)


def rotary(r=.46, n=9, seg=14, nfin=11):
    """engine of 1914-1918 that turns together with the propeller (Clerget, Le Rhone, Gnome); front at x = 0. Bind it to the propeller"""
    out = [spin([(-.34, 0), (-.34, .12), (-.30, .175), (-.05, .175), (-.03, .165), (-.02, .10), (.0, .075), (.03, .07), (.03, 0)], 32, "steel rough=.4 tarnish=.5")]
    a = np.arange(n) * 2 * np.pi / n
    out.append(rivets([(-.024, .135 * math.cos(t), .135 * math.sin(t)) for t in np.arange(18) * np.pi / 9], .008, "steel", [(1, 0, 0)] * 18))
    c = fins(.066, .20, nfin, .45, seg, "steel rough=.5 tarnish=.5", .05).move(0, 0, .17) + lathe([(.052, .36), (.06, .365), (.062, .41), (.05, .425), (0, .425)], seg, "steel rough=.45")
    c = c + tube(path([(.052, .015, .16), (.062, .022, .30), (.055, .02, .45)], 8), .0075, 8, "steel wear=.5") + tube(path([(.052, -.015, .16), (.062, -.022, .30), (.055, -.02, .45)], 8), .0075, 8, "steel wear=.5")
    for s in (-1, 1):
        c = c + box(.075, .016, .018, "steel", .003).rot("y", 8).move(.02, s * .02, .452) + cyl(.010, .035, 8, "steel").move(-.01, s * .02, .415)
    c = c + tube(path([(-.11, .0, .15), (-.115, .012, .30), (-.07, .01, .40)], 8), .021, 10, "copper tarnish=.6") + cyl(.009, .05, 8, "bone").rot("y", 80).move(-.045, .0, .35)
    c = c + tube([(-.02, 0, .345), (-.16, .0, .165)], .0022, 5, "brass")
    out += [c.move(-.15, 0, 0).rot("x", math.degrees(t)) for t in a]
    return join(out).scale(r / .46)


def inline(n=6, l=1.25, r=.062, h=.24, mat="castiron", exhaust=1):
    """upper half of an upright water-cooled engine as it looks out of the nose of machines of 1914-1930: cylinders, cam shaft, pipes; rear end at x = -l"""
    out = []
    for i in range(n):
        x = -l * (i + .5) / n
        c = lathe([(r, 0), (r * 1.02, h * .12), (r, h * .2), (r, h * .78), (r * .92, h * .86), (r * .5, h * .9), (0, h * .9)], 18, mat)
        c = c + box(r * .5, r * 2.1, r * .5, "steel", .004).move(0, 0, h * .97) + cyl(.012, .05, 8, "brass", "y").move(0, r * .5, h * .7) + ball(.012, "steel", 8).move(0, -r * .8, h)
        c = c + tube(path([(0, 0, h * .92), (0, -r * .5, h * 1.02), (0, -r * 1.0, h * .92)], 6), .006, 6, "steel")
        c = c + pipe(path([(0, exhaust * r * .7, h * .6), (0, exhaust * r * 1.5, h * .62), (-.05, exhaust * r * 1.9, h * .62)], 8), .021, .002, .02, None, 10)
        out.append(c.move(x, 0, 0))
    out.append(cyl(.020, l * .98, 12, "alu rough=.5", "x", .004).move(-l * .99, 0, h * 1.02))
    out.append(tube(np.array([(-l * .02, -r * 1.15, h * .5), (-l * .98, -r * 1.15, h * .5)]), .017, 10, "copper tarnish=.6"))
    out.append(tube(np.array([(-l * .02, 0, h * 1.13), (-l * .98, 0, h * 1.13)]), .012, 8, "brass tarnish=.5"))
    return join(out)


def wheel(d=.6, w=.17, style="disc", color="#8d9698", seg=40, tread=5, hub=None):
    """wheel turning round y. style: disc (smooth cover), spoke (wire wheel under cloth, 1914-1925), dish (pressed with holes), bolt (split hub with bolts)"""
    r, h = d / 2, w / 2
    ri = r - w * (.62 if style != "spoke" else .9)
    a = np.linspace(0, np.pi, 21)
    pr = [(ri + (r - ri) * np.sin(t) ** .62, -h * np.cos(t) * (1 if abs(np.cos(t)) < .9 else .97)) for t in a]
    p = []
    for k, (q, y) in enumerate(pr):
        p.append((q, y))
    ty = lathe(p, seg, "rubber #232221", "y")
    out = [ty]
    for k in range(tread):                                      # grooves
        y = (k - (tread - 1) / 2) * w * .15
        q = ri + (r - ri) * max(1 - (y / h) ** 2, 0) ** .31
        out.append(lathe([(q + .0015, y - .004), (q + .0025, y), (q + .0015, y + .004)], seg, "rubber #0f0f0f", "y"))
    m = "paint %s wear=.4 dirt=.4 streak=0" % color
    if style == "spoke":
        f = w * .62
        for s in (-1, 1):
            out.append(lathe([(ri + .004, s * h * .42), (ri * .97, s * h * .55), (.09 * r / .35, s * f), (.035, s * (f + .012)), (.035, s * (f + .05)), (.026, s * (f + .055)), (0, s * (f + .055))][::s], seg, m, "y"))
            out.append(cyl(.006, .02, 6, "brass", "y").move(ri * .62, s * f * .93, 0))
    else:
        for s in (-1, 1):
            e = s * h
            if style == "disc":
                q = [(ri + .003, e * .62), (ri * .93, e * .80), (ri * .90, e * .74), (ri * .5, e * .82), (.05, e * .92), (.045, e * 1.02), (0, e * 1.04)]
            elif style == "dish":
                q = [(ri + .003, e * .62), (ri * .92, e * .82), (ri * .86, e * .66), (ri * .5, e * .5), (ri * .36, e * .80), (.05, e * .9), (.045, e * 1.05), (0, e * 1.07)]
            else:
                q = [(ri + .003, e * .62), (ri * .92, e * .82), (ri * .84, e * .70), (ri * .62, e * .66), (ri * .56, e * .84), (.055, e * .92), (.045, e * 1.05), (0, e * 1.07)]
            out.append(lathe(q[::s], seg, m, "y"))
            if style != "disc":
                k = 8 if style == "dish" else 10
                for t in np.arange(k) * 2 * np.pi / k:
                    if style == "dish":
                        out.append(cyl(ri * .12, .004, 12, DARK, "y").move(ri * .66 * math.cos(t), e * .585 - .002, ri * .66 * math.sin(t)))
                    else:
                        out.append(cyl(.007, .014, 6, "steel", "y").move(ri * .70 * math.cos(t), e * .70 - .007, ri * .70 * math.sin(t)))
    return join(out)


# ---------------------------------------------------------------- guns, bombs, pods
def gun(kind="mg", l=None):
    """gun along +x, muzzle at x = 0, everything else behind it. mg: thin barrel (.303, MG 17); jacket: cooling jacket with holes (Browning, MG 131); vickers: WW1 gun with body, spade cover and belt chute; spandau: with slotted jacket;
    cannon: 20 mm barrel with recoil spring; long: smooth fairing as on the Spitfire; heavy: 23-37 mm with muzzle brake; lewis: drum gun on a ring"""
    m, d = "gunmetal #55585c wear=.7", "gunmetal #43464a wear=.6"
    bore = cyl(.006, .012, 10, DARK, "x").move(-.010, 0, 0)
    if kind == "mg":
        l = l or .5
        return spin([(-l, .011), (-.05, .010), (-.05, .013), (0, .012), (.001, .006)], 14, m) + bore
    if kind == "jacket":
        l = l or .8
        p = spin([(-l, .024), (-.12, .024), (-.115, .020), (-.10, .012), (-.05, .012), (-.045, .017), (0, .019), (.001, .008)], 16, m) + bore
        h = cyl(.0065, .003, 8, DARK)
        out = [p]
        for i in range(int((l - .16) / .045)):
            for k in range(6):
                out.append(h.move(0, 0, .0225).rot("x", 60 * k + 30 * (i % 2)).move(-.16 - i * .045, 0, 0))
        return join(out)
    if kind in ("vickers", "spandau"):
        p = spin([(-.62, .040), (-.10, .040), (-.09, .034), (-.08, .018), (-.02, .016), (0, .022), (.001, .009)], 20, m) + bore
        out = [p]
        for i in range(9 if kind == "vickers" else 11):
            for k in range(8):
                s = box(.045, .006, .004, DARK) if kind == "vickers" else box(.032, .009, .004, DARK)
                out.append(s.move(-.14 - i * (.055 if kind == "vickers" else .043), 0, .0395).rot("x", 45 * k + (22 if kind == "vickers" and i % 2 else 0)))
        b = box(.42, .075, .135, d, .008).move(-.83, 0, -.012)
        out += [b, box(.20, .03, .06, d, .008).move(-.80, .052, .0), cyl(.022, .10, 12, m, "x").move(-1.13, 0, .02), box(.05, .10, .05, d, .008).move(-1.06, 0, -.03)]
        out += [tube([(-.80, -.05, .03), (-.80, -.10, .06), (-.74, -.10, .08)], .009, 8, "steel")]
        out += [cyl(.004, .03, 6, "steel").move(-.09, 0, .034), box(.012, .02, .035, "steel", .003).move(-1.0, 0, .075)]
        return join(out)
    if kind == "cannon":
        l = l or .9
        out = [spin([(-l, .022), (-.5 * l, .021), (-.12, .017), (-.10, .017), (-.095, .024), (0, .024), (.001, .012)], 18, m), cyl(.010, .012, 12, DARK, "x").move(-.010, 0, 0)]
        a = np.linspace(0, 2 * np.pi * 14, 170)
        out.append(tube(np.stack([-l * .52 - a / a[-1] * l * .3, .027 * np.cos(a), .027 * np.sin(a)], 1), .0045, 6, "steel"))
        return join(out)
    if kind == "long":
        l = l or .78
        return join([spin([(-l, .058), (-l * .75, .053), (-l * .3, .040), (-.09, .033), (-.085, .024), (-.03, .023), (-.028, .029), (0, .029), (.001, .013)], 22, "paint #6a727b wear=.3 dirt=.3 streak=0"), cyl(.011, .014, 12, DARK, "x").move(-.012, 0, 0)])
    if kind == "heavy":
        l = l or 1.0
        out = [spin([(-l, .036), (-.16, .030), (-.155, .040), (-.03, .042), (0, .040), (.001, .02)], 20, m), cyl(.017, .012, 14, DARK, "x").move(-.010, 0, 0)]
        out += [box(.05, .10, .018, DARK).move(-.09, 0, 0), box(.05, .018, .10, DARK).move(-.09, 0, 0)]
        return join(out)
    if kind == "lewis":
        out = [gun("mg", .55), spin([(-1.0, .030), (-.45, .028), (-.44, .012)], 16, d), cyl(.10, .055, 28, d, "z", .006).move(-.72, 0, .045), cyl(.028, .012, 14, m).move(-.72, 0, .10), box(.14, .035, .07, d, .008).move(-1.05, 0, -.01), box(.03, .03, .12, "walnut", .008).rot("y", 14).move(-1.10, 0, -.09)]
        return join(out)
    raise ValueError("gun kinds: mg jacket vickers spandau cannon long heavy lewis")


def bomb(l=1.2, d=.28, color="#4b4f3c", band="#a5332a", tail="box"):
    """bomb with its nose at +x, centre at the origin; tail box, ring or drum"""
    r = d / 2
    m = "paint %s wear=.3 dirt=.3 streak=0" % color
    out = [spin([(-l * .30, r * .45), (-l * .20, r * .80), (-l * .08, r * .98), (l * .18, r), (l * .32, r * .90), (l * .42, r * .62), (l * .47, r * .34), (l * .48, r * .16), (l * .5, r * .14), (l * .5, 0)], 24, m)]
    out.append(spin([(l * .335, r * .885), (l * .345, r * .875), (l * .365, r * .82), (l * .366, r * .80)], 24, "paint %s wear=.2 streak=0" % band).push(.002))
    f = plate([(-l * .5, r * .95), (-l * .34, r * .95), (-l * .22, r * .5), (-l * .26, r * .2), (-l * .5, r * .1)], .006, m)
    out += [f.rot("x", 45 + 90 * k) for k in range(4)]
    out.append(spin([(-l * .5, r * .10), (-l * .30, r * .46)], 16, m))
    if tail == "box":
        q = r * .95 * math.sqrt(.5)
        out.append(rim([(-l * .36, q, -q), (-l * .36, q, q), (-l * .36, -q, q), (-l * .36, -q, -q)], .004, l * .13, m, m, end=False))
    else:
        out.append(pipe([(-l * .33, 0, 0), (-l * .40, 0, 0), (-l * .45, 0, 0), (-l * .5, 0, 0)], r * .95, .006, l * .15, None, 24, m, m))
    out += [tube([(l * .1, 0, r * .95), (l * .12, 0, r * 1.18), (l * .14, 0, r * .95)], .010, 8, "steel")]
    return join(out)


def pod(l=2.2, d=.42, color="#8d979c", fins=0, seam=True, pylon=0.0):
    """drop tank or tip tank along x, centre at the origin; pylon: height of the carrier above it"""
    r, m = d / 2, "paint %s wear=.35 dirt=.4 streak=0" % color
    s = np.linspace(-1, 1, 33)
    e = np.where(s > 0, 1 - np.abs(s) ** 2.6, 1 - np.abs(s) ** 2.1)
    out = [spin([(x * l / 2, r * max(q, 0) ** .72) for x, q in zip(s, e)], 32, m)]
    if seam:
        q = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        for x in (-l * .12, l * .14):
            k = r * (1 - abs(2 * x / l) ** 2.4) ** .72
            out.append(tube(np.stack([0 * q + x, k * np.cos(q), k * np.sin(q)], 1), .005, 6, m, closed=True))
        out.append(cyl(.035, .012, 16, "steel", "z", .003).move(l * .26, 0, r * .80))
    for k in range(fins):
        out.append(plate([(-l * .5, r * .9), (-l * .40, r * .9), (-l * .26, r * .3), (-l * .5, r * .1)], .010, m).rot("x", 90 * k + 45))
    if pylon:
        out.append(body([(-l * .18, .008, r * .8, r + pylon), (-l * .08, .035, r * .8, r + pylon), (l * .10, .04, r * .8, r + pylon), (l * .17, .012, r * .8, r + pylon)], 20, m))
    return join(out)


def rocket(l=1.4, d=.09, head=.15, color="#4b4f3c"):
    m = "paint %s wear=.4 streak=0" % color
    out = [spin([(-l * .5, 0), (-l * .5, d * .40), (l * .25, d * .42), (l * .26, head / 2), (l * .40, head / 2), (l * .47, head * .3), (l * .5, .01), (l * .5, 0)], 18, m)]
    return join(out + [plate([(-l * .5, d * 1.5), (-l * .40, d * 1.5), (-l * .33, d * .3), (-l * .5, d * .3)], .005, m).rot("x", 45 + 90 * k) for k in range(4)])


# ---------------------------------------------------------------- crew and cockpit
CREW = dict(                                                    # coat, helmet, life jacket, scarf, mask, goggles
    raf=dict(coat="wool #4a5361", helmet="leather #4a3020", vest="cotton #b8912e dirt=.4", mask="leather #3a3b34", scarf=None, goggles="up"), usaaf=dict(coat="leather #4c3322", helmet="leather #3f2a1b", vest="cotton #b8912e dirt=.4", mask=None, scarf="silk #c9c4b4", goggles="up"),
    luft=dict(coat="wool #59606a", helmet="leather #4e3626", vest="cotton #b39238 dirt=.4", mask=None, scarf=None, goggles="up"), ww1=dict(coat="leather #35241a", helmet="leather #3a271a", vest=None, mask=None, scarf="silk #cfc8b6", goggles="down"),
    soviet=dict(coat="leather #35261c", helmet="leather #3a2a1e", vest=None, mask=None, scarf=None, goggles="up"), japan=dict(coat="cotton #5c5636", helmet="leather #4e3323", vest="cotton #6f6a43", mask=None, scarf="silk #d4cfc2", goggles="up"),
    jet=dict(coat="cotton #4d5548", helmet="leather #3b2c20", vest=None, mask="rubber #3b3d3a", scarf=None, goggles="up"), white=dict(coat="cotton #5a6250", helmet="paint #c9c8c0 wear=.1", vest="cotton #a8762c", mask="rubber #2f3230", scarf=None, goggles="visor"))


def pilot(style="raf", skin="#b98463", bust=False, h=.0105, **kw):
    """seated airman, hip point at the origin, looking along +x, eyes about .78 m above the hips. style: see CREW; single things can be changed (coat=, helmet=, scarf=None ...); bust: without legs"""
    o = {**CREW[style], **kw}
    s = Sculpt()
    s.ell((-.03, 0, .16), (.125, .165, .20), k=.05).ell((-.02, 0, .38), (.13, .185, .19), k=.06)
    for y in (-1, 1):
        s.cap((-.03, y * .07, .545), (-.02, y * .170, .485), .040, .056, k=.05)
        e = (.05, y * .245, .245)
        w = (.33, y * .155, .20) if y > 0 else (.35, -.045, .235)
        s.cap((-.02, y * .190, .475), e, .056, .047, k=.03).cap(e, w, .046, .035, k=.02)
        if not bust:
            s.cap((.0, y * .09, .03), (.42, y * .14, .14), .092, .070, k=.04).cap((.42, y * .14, .14), (.66, y * .12, -.22), .066, .052, k=.03)
    s.cap((-.02, 0, .50), (.0, 0, .58), .075, .06, k=.04)
    def crease(P):
        x, y, z = P.T
        a, b = np.sin(z * 55 + x * 23 + 2.2 * np.sin(y * 19 + x * 13 + 1)), np.sin(z * 34 - x * 36 + 2 * np.sin(y * 26 - z * 9))
        return .0018 - .0050 * np.exp(-(a / .34) ** 2) - .0038 * np.exp(-(b / .30) ** 2)
    s.bump(crease)
    out = [s.mesh(h * 1.5, mat=o["coat"]).decimate(.30)]
    g = Sculpt()
    for y in (-1, 1):
        w = np.array((.36, y * .150, .205) if y > 0 else (.38, -.040, .245))
        g.ell(w + (.015, 0, 0), (.046, .034, .042), k=.02)
        g.line([w + (.03, -y * .02, .02), w + (.055, -y * .045, .0), w + (.03, -y * .06, -.02)], [.016, .015, .013], k=.015)
        if not bust:
            g.cap((.66, y * .12, -.22), (.68, y * .12, -.30), .058, .056, k=.02).ell((.735, y * .12, -.325), (.12, .046, .042), k=.03)
    out.append(g.mesh(h * 1.2, mat="leather #2e2119").decimate(.35))
    f = Sculpt(sym=True)                                        # face
    f.ell((.012, 0, .775), (.092, .074, .108), k=.02).ell((.048, 0, .705), (.050, .050, .052), k=.03).cap((.0, 0, .60), (.0, 0, .70), .052, .055, k=.03)
    f.cap((.092, 0, .782), (.112, 0, .742), .010, .0145, k=.018).ball((.104, .011, .738), .009, k=.01).cap((.082, .012, .800), (.078, .045, .800), .013, .011, k=.015)
    f.cut("ell", (.100, .031, .778), (.022, .017, .011), k=.010).ell((.082, .031, .776), (.013, .014, .011), k=.004)
    f.cap((.090, .0, .712), (.082, .020, .711), .0085, .006, k=.006).cut("cap", (.104, .0, .7165), (.090, .022, .716), .0035, .002, k=.004)
    f.ball((.083, 0, .678), .018, k=.02).ell((.050, .048, .735), (.030, .020, .030), k=.02)
    out.append(f.mesh(h * .55, mat="skin %s" % skin).decimate(.45))
    c = Sculpt(sym=True)                                        # helmet
    hard = o["goggles"] == "visor"
    e = .012 if not hard else .034
    c.ell((.002, 0, .790), (.097 + e, .079 + e, .098 + e), k=.02).cap((-.02, 0, .66), (-.02, 0, .74), .062 + e * .5, .072 + e * .5, k=.03)
    c.cut("ell", (.125, 0, .733 if not hard else .74), (.085, .064 if not hard else .08, .092 if not hard else .085), k=.012)
    c.ell((.012, .080 + e * .6, .755), (.036, .018, .042), k=.012)
    if not hard:
        c.bump(lambda P: -.0022 * np.exp(-((np.abs(P[:, 1]) - .030) / .0035) ** 2) * (P[:, 2] > .80))
    out.append(c.mesh(h * .6, mat=o["helmet"]).decimate(.22))
    if o["goggles"] in ("up", "down"):
        z, x, tl = (.862, .079, 38) if o["goggles"] == "up" else (.786, .108, 0)
        for y in (-1, 1):
            q = lathe([(.026, -.010), (.030, -.004), (.030, .006), (.025, .008)], 18, "leather #2b2018").scale((1, .78, 1)).rot("y", 90).rot("x", y * 8)
            q = q + lathe([(.026, .004), (.012, .008), (0, .009)], 18, "glass #9fb0a8").scale((1, .78, 1)).rot("y", 90).rot("x", y * 8)
            out.append(q.rot("z", y * 16).rot("y", -tl).move(x, y * .033, z))
        out.append(box(.008, .02, .008, "steel", .002).move(x + .004, 0, z))
        a = np.linspace(.9, 2 * np.pi - .9, 24)
        k = .015
        out.append(strip(np.stack([.004 + (.096 + k) * np.cos(a) * (.92 if tl else 1), (.078 + k) * np.sin(a), z - (.018 if tl else 0) * (1 - np.cos(a))], 1), np.stack([np.cos(a), np.sin(a), 0 * a], 1), .016, .003, .003, "leather #2b2018"))
    if hard:
        a = np.linspace(-1.25, 1.25, 17)
        out.append(grid(np.stack([np.stack([.008 + (.128 + .006 * q) * np.cos(a), .112 * np.sin(a), 0 * a + .845 - .05 * q], 1) for q in (0, .5, 1.0)]), mat="paint #1c2320 rough=.12 wear=0 dirt=0").solid(.004))
    if o["mask"]:
        k = Sculpt(sym=True)
        k.ell((.098, 0, .702), (.034, .040, .044), k=.02).cap((.118, 0, .700), (.146, 0, .690), .021, .018, k=.012).cap((.08, .035, .71), (.03, .078, .735), .010, .008, k=.01)
        out.append(k.mesh(h * .6, mat=o["mask"]).decimate(.4))
        out.append(tube(path([(.142, 0, .688), (.152, .01, .63), (.12, .05, .52), (.10, .10, .36)], 16), .0135, 10, "rubber #35352f"))
    if o["vest"]:
        v = Sculpt(sym=True)
        v.line([(-.08, .05, .575), (-.02, .085, .565), (.06, .075, .52), (.105, .070, .42), (.105, .075, .30), (.085, .075, .20)], [.028, .036, .042, .048, .050, .042], k=.03)
        v.bump(lambda P: .003 * np.sin(P[:, 2] * 105))
        out.append(v.mesh(h * 1.1, mat=o["vest"]).decimate(.3))
        out.append(strip(path([(.125, -.13, .25), (.15, 0, .25), (.125, .13, .25)], 9), (1, 0, 0), .022, .004, .02, "canvas #8a7a4c"))
    if o["scarf"]:
        q = Sculpt(sym=True)
        q.line([(-.06, .035, .600), (-.03, .075, .600), (.03, .072, .590), (.072, .02, .575)], .030, k=.03).cap((.082, .0, .575), (.115, .015, .44), .026, .030, k=.02)
        q.bump(lambda P: .0035 * np.sin(P[:, 2] * 130 + P[:, 1] * 60))
        out.append(q.mesh(h, mat=o["scarf"]).decimate(.35))
    for y in (-1, 1):                                           # shoulder straps
        P = path([(-.14, y * .055, .50), (-.03, y * .085, .565), (.075, y * .080, .50), (.125, y * .055, .38), (.125, y * .02, .24)], 14)
        c0 = np.array([-.03, 0, .36])
        N = P - c0
        N[:, 1] *= .4
        out.append(strip(P + N / np.linalg.norm(N, axis=1)[:, None] * (.036 if o["vest"] else .014), N, .042, .004, .004, "canvas #8d8263"))
    return join(out)


def seat(w=.42, h=.62, color="#4a4f45", pad="leather #33251a"):
    """bucket seat, hip point at the origin, facing +x"""
    m = "paint %s wear=.5 dirt=.3 streak=0" % color
    a = np.linspace(-1, 1, 15)
    W = w / 2
    y, d = W * np.sin(a * np.pi / 2) ** 1.0, np.abs(a) ** 3.5
    back = np.stack([np.stack([-.16 - .10 * q + .17 * d * (1 - .55 * q), y, 0 * a - .09 + h * q - .05 * d * q], 1) for q in np.linspace(0, 1, 6)])
    p = grid(back, mat=m).solid(.008, 0)
    pan = np.stack([np.stack([0 * a + x, y, -.09 + .11 * d * np.clip((.26 - x) / .3, .2, 1) - .02 * np.cos(a * 1.4) * 0], 1) for x in np.linspace(-.165, .24, 6)])
    out = [p, grid(pan, mat=m).solid(.008, 0), box(.36, w * .8, .05, pad, .02).move(.03, 0, -.06), box(.05, w * .72, h * .62, pad, .02).rot("y", -9).move(-.17, 0, .24)]
    out += [tube([(-.17, s * W * .7, -.09), (-.19, s * W * .7, -.30)], .012, 8, m) for s in (-1, 1)] + [tube([(.2, s * W * .7, -.09), (.22, s * W * .7, -.30)], .012, 8, m) for s in (-1, 1)]
    return join(out)


def stick(kind="spade", h=.42):
    """control column, foot at the origin"""
    out = [tube([(0, 0, 0), (0, 0, h * .55), (-.02, 0, h * .8)], .014, 10, "paint #26282a wear=.5")]
    if kind == "spade":
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        out.append(tube(np.stack([0 * a - .025, .072 * np.sin(a), h + .02 + .062 * np.cos(a)], 1), .012, 8, "rubber", closed=True))
        out.append(tube([(-.02, 0, h * .8), (-.025, 0, h + .02)], .012, 8, "paint #26282a wear=.5"))
        out.append(tube([(-.025, -.07, h + .02), (-.025, .07, h + .02)], .009, 8, "paint #26282a wear=.5"))
        out.append(box(.024, .045, .022, "brass", .004).move(-.036, 0, h + .02))
    elif kind == "wheel":
        a = np.linspace(-2.2, 2.2, 26)
        out.append(tube(np.stack([0 * a - .03, .15 * np.sin(a), h + .02 - .11 * np.cos(a)], 1), .011, 8, "rubber"))
        out.append(tube([(-.03, -.13, h), (-.03, .13, h)], .009, 8, "steel"))
    else:
        out.append(tube(path([(-.02, 0, h * .8), (-.03, 0, h * .9), (-.02, 0, h + .02), (-.01, 0, h + .06)], 10), [.015, .017, .018, .019, .020, .020, .019, .019, .018, .015], 10, "rubber"))
        out.append(box(.012, .012, .03, "paint #8e2a24", .002).move(.012, 0, h + .02))
    return join(out)


def _dials(name):
    """eight instrument faces on one picture (4 x 2)"""
    n, W = 160, np.zeros((320, 640, 3), np.float32) + .02
    rg = np.random.default_rng(3)
    U, V = np.meshgrid((np.arange(n) + .5) / n - .5, (np.arange(n) + .5) / n - .5)
    for k in range(8):
        a0, a1, st = rg.uniform(200, 235), rg.uniform(-50, -20), int(rg.integers(8, 14))
        lay = [("#121314", disc(.5))]
        for i in range(st * 2 + 1):
            t = math.radians(a0 + (a1 - a0) * i / st / 2)
            lay.append(("#d8d6c8", stroke([(math.cos(t) * (.36 if i % 2 else .32), math.sin(t) * (.36 if i % 2 else .32)), (math.cos(t) * .43, math.sin(t) * .43)], .018 if i % 2 else .03)))
        t = math.radians(rg.uniform(20, 200))
        lay += [("#e2dcc0", stroke([(-.08 * math.cos(t), -.08 * math.sin(t)), (.30 * math.cos(t), .30 * math.sin(t))], .035)), ("#b9b7aa", rect(.2, .03, (0, -.18))), ("#8f8c80", rect(.14, .02, (0, -.24)))]
        if k == 2:
            lay = [("#121314", disc(.5)), ("#4d6a80", both_in(disc(.42), lambda u, v: -(v - .02 * u))), ("#4a3a28", both_in(disc(.42), lambda u, v: v - .02 * u)), ("#e2dcc0", rect(.5, .02))]
        c, al = Art(*lay).draw(U, V, 1 / n)
        r, q = divmod(k, 4)
        W[r * n:(r + 1) * n, q * n:(q + 1) * n] = c * al[..., None] + .03 * (1 - al[..., None])
    im = image(name, W)
    m = mat.Net(name)
    x = m.t.nodes.new("ShaderNodeTexImage")
    x.image = im
    m.t.links.new(m.uv(1.0), x.inputs[0])
    return m.finish(x.outputs[0], .25, 0, None, Coat_Weight=1.0, Coat_Roughness=.05)


mat.define("dials", _dials)


def dashboard(w=.7, h=.42, n=3, color="#1d1f1f", top=.5, sight=True):
    """instrument panel seen from -x, centre of its lower edge at the origin. top: how round its upper edge is; sight: reflector gun sight"""
    a = np.linspace(0, np.pi, 25)
    o = [(-w / 2, 0), (w / 2, 0)] + [(w / 2 * np.sign(math.cos(t)) * abs(math.cos(t)) ** top, h * (.45 + .55 * math.sin(t) ** .8)) for t in a]
    out = [plate(o, .012, "paint %s wear=.35 dirt=.2 streak=0" % color, plane="yz", bevel=.002)]
    rg = np.random.default_rng(2)
    r0 = min(w / 7.2, h / (n * 2.3))
    for j in range(n):
        z = h * (.16 + .70 * j / max(n - 1, 1)) - (.03 if j == n - 1 else 0)
        m = 5 if j < n - 1 else 3
        for i in range(m):
            r = r0 * (1.0 if (i % 2 == 0) else .72)
            y = (i - (m - 1) / 2) * w * .185
            k = int(rg.integers(8))
            d = lathe([(0, .0), (r * .92, .0)], 20, "dials")
            q = d.v[d.lv]
            d.uv = np.stack([((k % 4) + .5 + q[:, 1] / r * -.5) / 4, ((k // 4) + .5 + q[:, 0] / r * .5) / 2], 1)
            out.append((d + lathe([(r * .92, .002), (r * .95, .006), (r * 1.06, .005), (r * 1.08, 0)], 20, "paint #111212 wear=.4")).xf(np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)).move(-.008, y, z))
    out += [cyl(.008, .012, 8, "steel wear=.4", "x").move(-.018, float(y), float(z)) for y, z in zip(np.linspace(-w * .44, w * .44, 11), rg.uniform(.012, .022, 11))]
    if sight:
        out += [box(.09, .055, .06, "paint #1a1b1b wear=.4", .006).move(-.04, 0, h + .02), cyl(.026, .03, 16, "paint #1a1b1b wear=.4").move(-.05, 0, h + .05), box(.002, .06, .075, GLASS).rot("y", 45).move(-.04, 0, h + .125), box(.09, .05, .03, "leather #2a1f17", .012).move(-.10, 0, h + .02)]
    return join(out)


# ================================================================ turrets
def lod(p, ratio):
    """fewer triangles for things that are small or behind glass"""
    return p if ratio >= 1 else p.decimate(ratio)


MADE = {}


def airman(style="raf", bust=True, detail=1.0, **kw):
    """pilot() with fewer triangles, kept in memory: a crew of the same men is made only once"""
    k = repr((style, bust, detail, sorted(kw.items())))
    if k not in MADE:
        MADE[k] = lod(pilot(style, bust=bust, **kw), detail)
    return MADE[k]


TURRETS = dict(                                                 # out: outline (radius, height) from below to the top in parts of r; glass: heights between which it is glazed; hoops: heights of rings; bars: degrees from the front; gun: height of the guns; solid: degrees between which it is metal
    dome=dict(out=[(1.0, -.12), (1.0, .06), (.985, .28), (.92, .52), (.79, .72), (.58, .88), (.30, .97), (0, 1.0)], glass=(.08, 2), hoops=(.08, .46), bars=(35, 80, 130, 180, 230, 280, 325), gun=.40, solid=None),
    cupola=dict(out=[(1.0, -.12), (1.0, .20), (1.0, .55), (.97, .86), (.86, 1.10), (.62, 1.26), (.30, 1.33), (0, 1.35)], glass=(.24, 2), hoops=(.24, .62, 1.06), bars=(30, 62, 100, 140, 180, 220, 260, 298, 330), gun=.44, solid=(148, 212)),
    drum=dict(out=[(0, -.98), (.62, -.95), (.90, -.80), (.985, -.52), (1.0, -.1), (.99, .34), (.93, .66), (.76, .88), (.44, .99), (0, 1.02)], glass=(-.62, .90), hoops=(-.62, -.05, .52, .90), bars=(34, 60, 92, 122, 238, 268, 300, 326), gun=-.02, solid=(122, 238)),
    barbette=dict(out=[(1.0, -.15), (1.0, .05), (.97, .16), (.86, .29), (.62, .39), (.30, .435), (0, .44)], glass=(9, 9), hoops=(.05,), bars=(), gun=.17, solid=None),
    ball=dict(out=[(0, -1), (.38, -.925), (.71, -.71), (.925, -.38), (1, 0), (.925, .38), (.71, .71), (.38, .925), (0, 1)], glass=(9, 9), hoops=(-.71, .71), bars=(90, 270), gun=.0, solid=None))


def turret(kind="dome", r=.56, guns=2, barrel="mg", l=.62, spread=.17, tilt=3.0, color="#2b2d2c", w=.026, crew="raf", detail=.22, seg=36, nz=13, slot=(.20, .22), crew_kw={}, **own):
    """gun turret: middle of its ring at the origin, guns along +x. kind: dome (low glass dome on the back: FN.50), cupola (tall, metal behind: Sperry, Martin), drum (upright glass drum for nose and tail: FN.5, FN.20, Emerson),
    barbette (remote or low metal turret: B-29), ball (Sperry belly turret). guns 1, 2 or 4; l: metres of barrel that stick out; spread: half the distance between them; tilt: degrees they point up;
    own: change the outline: out, glass, hoops, bars, gun, solid (see TURRETS). Returns the Part; muzzles(...) gives the places of the muzzles"""
    k = {**TURRETS[kind], **own}
    O = path(np.array(k["out"], float) * r, nz)
    O[:, 0] = np.maximum(O[:, 0], 0)
    zs = sorted(v * r for v in (*[q for q in k["glass"]], *k["hoops"]) if O[0, 1] < v * r < O[-1, 1])
    O = np.unique(np.concatenate([O] + [np.c_[np.interp(zs, O[:, 1], O[:, 0]), zs]] if zs else [O]).round(5), axis=0)
    O = O[np.argsort(O[:, 1] + 1e-6 * np.where(O[:, 1] > 0, -O[:, 0], O[:, 0]))]
    A = np.radians(np.unique(np.r_[np.linspace(0, 360, seg + 1), k["bars"]]))
    P = np.stack([O[:, :1] * np.cos(A), O[:, :1] * np.sin(A), np.repeat(O[:, 1:], len(A), 1)], -1)
    d = np.gradient(O, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    N = np.stack([n[:, :1] * np.cos(A), n[:, :1] * np.sin(A), np.repeat(n[:, 1:], len(A), 1)], -1)
    m = "paint %s wear=.4 dirt=.3 streak=0" % color
    s = outward(grid(P, mat=GLASS), (0, 0, (O[0, 1] + O[-1, 1]) / 2))
    c = s.centers()
    a = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360
    metal = (c[:, 2] < k["glass"][0] * r) | (c[:, 2] > k["glass"][1] * r)
    if k["solid"]:
        metal |= (a > k["solid"][0]) & (a < k["solid"][1])
    out = [s.mat(m, metal)]
    for h in k["hoops"]:
        i = int(np.argmin(np.abs(O[:, 1] - h * r)))
        out.append(strip(P[i, :-1], N[i, :-1], w, .007, .005, m, closed=True))
    lo = k["glass"][0] * r if k["glass"][0] < 5 else O[0, 1]
    rows = (O[:, 1] >= lo - 1e-6) & (O[:, 0] > .02 * r)
    for b in k["bars"]:
        j = int(np.argmin(np.abs(A - math.radians(b % 360))))
        out.append(strip(P[rows, j], N[rows, j], w, .007, .005, m))
    g = k["gun"] * r
    R = lambda z: np.interp(z, O[:, 1], O[:, 0])
    offs = [(0, 0)] if guns == 1 else [(1, 0), (-1, 0)] if guns == 2 else [(1, .06), (1, -.06), (-1, .06), (-1, -.06)]
    if guns:
        n0 = len(out)
        for s_ in sorted({q[0] for q in offs}):                 # slots the guns come out of
            y = s_ * spread
            z = np.linspace(max(g - slot[0], O[0, 1] + .02), min(g + slot[1], O[-1, 1] - .03), 12)
            z = z[R(z) > abs(y) + .03]
            x = np.sqrt(R(z) ** 2 - y * y)
            i = np.array([int(np.argmin(np.abs(O[:, 1] - q))) for q in z])
            nn = np.stack([n[i, 0] * x / R(z), n[i, 0] * y / R(z), n[i, 1]], 1)
            out.append(strip(np.stack([x, 0 * x + y, z], 1), nn, .058, .004, .004, DARK))
            out += [strip(np.stack([x, 0 * x + y + e, z], 1), nn, .012, .009, .004, m) for e in (-.034, .034)]
        b = gun(barrel, l + .10) + box(.40, .066, .115, "gunmetal #43464a wear=.6", .008).move(-l - .27, 0, -.012) + box(.10, .10, .05, "gunmetal #55585c wear=.6", .006).move(-l - .34, 0, .035)
        b = b + sweep(path([(-l - .24, .04, -.01), (-l - .24, .10, -.06), (-l - .26, .12, -.20), (-l - .30, .10, -.36)], 9), ring(8, 1, k=4) * (.035, .012), "brass tarnish=.7", up=(1, 0, 0))
        for y, z in offs:
            q = b if y >= 0 else b.mirror("y")
            out.append(q.move(math.sqrt(max(R(g) ** 2 - (y * spread) ** 2, .01)) + l, y * spread, g + z).rot("y", -tilt, about=(0, 0, g)))
        if kind not in ("barbette", "ball"):
            out += [box(.06, .05, .07, "paint #23241f wear=.4", .008).move(.34 * r, 0, g + .19), cyl(.012, 2 * spread, 8, "steel", "y").move(.22 * r, -spread, g), tube(np.stack([.9 * r * np.cos(A[:-1:2]), .9 * r * np.sin(A[:-1:2]), 0 * A[:-1:2] + max(.03 * r, O[0, 1] + .05)], 1), .016, 6, "steel tarnish=.5", closed=True)]
        out[n0:] = [lod(join(out[n0:]), .45 + detail)]
    if kind == "ball":
        for y in (-.62, .62):
            out.append(cyl(.16, .10, 20, m, "x", .01).move(math.sqrt(1 - .62 ** 2 * .5) * r * .86, y * r * .62, -.02))
        out.append(cyl(.30 * r, .03, 28, m, "x", .008).move(.955 * r, 0, -.02) + cyl(.25 * r, .034, 28, WINDOW, "x", .004).move(.957 * r, 0, -.02))
    elif crew and kind != "barbette":
        p = airman(crew, True, detail, **crew_kw)
        p = p.keep(p.centers()[:, 2] > max(O[0, 1] - (g - .62), .25)) if kind == "drum" else p
        out.append(p.move(-.20 * r, 0, g - .62))
    return join(out)


def muzzles(kind="dome", r=.56, guns=2, l=.62, spread=.17, tilt=3.0, **own):
    """places of the two muzzles of turret(...) with the same numbers"""
    k = {**TURRETS[kind], **own}
    g = k["gun"] * r
    t = math.radians(tilt)
    x = math.sqrt(max(r * r - spread ** 2, .01)) + l
    return [np.array([x * math.cos(t), s * spread, g + x * math.sin(t)]) for s in (1, -1)]


def gun_ring(r=.42, guns=1, kind="lewis", up=12.0, h=.26, color="#2f3130"):
    """open gun ring of a rear cockpit (Scarff ring): middle of the ring at the origin, gun along +x"""
    m = "paint %s wear=.5 dirt=.3 streak=0" % color
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    out = [tube(np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1), .020, 8, m, closed=True), tube(np.stack([(r - .035) * np.cos(a), (r - .035) * np.sin(a), 0 * a + .022], 1), .009, 6, "steel", closed=True)]
    t = np.linspace(-np.pi / 2, np.pi / 2, 15)
    B = np.stack([.10 + h * .55 * np.cos(t), r * .98 * np.sin(t), .02 + h * np.cos(t)], 1)
    out += [tube(B, .013, 8, m), tube([(-.12, r * .95, .02), tuple(B[11])], .009, 6, m), tube([(-.12, -r * .95, .02), tuple(B[3])], .009, 6, m), box(.07, .06 + .12 * (guns - 1), .05, "steel", .008).move(.10 + h * .55, 0, .04 + h)]
    g = gun(kind).move(.80, 0, 0)
    out += [g.rot("y", -up).move(.10 + h * .55, y, .11 + h) for y in ((0,) if guns == 1 else (-.075, .075))]
    return join(out)


def scoop_side(l=1.0, w=.3, h=.16, color="#5b6165", **kw):
    """scoop for the side or top of a body: turn it with .rot('x', ...); lies on z = 0 and stands up along +z"""
    return scoop(l, w, h, color=color, **kw).rot("x", 180)


WINDOW = "cabin window"


def _window(name):
    """dark cabin window: a room behind glass that is not modelled"""
    n = mat.Net(name)
    f = n.put("ShaderNodeLayerWeight", None, 1, Blend=.35)
    c = n.mix(n.ramp(n.noise(.6, 2, .5), .3, .7), mat.rgb("#0c1013"), mat.rgb("#232b2f"))
    return n.finish(c, n.math("ADD", .06, n.math("MULTIPLY", f, .05)), 0, None, tint=False, Specular_IOR_Level=.9)


mat.define(WINDOW, _window)


# ================================================================ the plane
RIG_FX = ("FX_Propeller",)
RIGS = dict(FighterA=(51.0, (15.4, 7.5), "Body"), JetFighter=(87.0, (43.5, 7.5), "Body"), BiplaneA=(37.2, (5.9, 7.5), "Body"), Bomber=(121.3, (48.2, 11.5), "planeBody"))


class Plane:
    """P = Plane("Spitfire", "FighterA", length=9.47); P.scheme(...); P.fuselage(rows); P.wing(...); ...; return P.done()
    length: real length in metres; it becomes the length of the game's model. res: metres per dot of the paint;
    fine: detail of small parts (propellers, crew, turrets, engines), 1 for fighters, .5 for the Bomber"""

    def __init__(self, name, rig="FighterA", length=9.0, res=None, seed=0, nose=None, size=1.0, fine=None):
        L, at, self.body = RIGS[rig]
        self.name, self.rig, self.seed = name, rig, seed
        self.fine = fine or (.5 if rig == "Bomber" else 1.0)    # detail of propellers, crew, turrets, engines, exhausts
        self.bones = set(rig_of(rig)["skeletons"][0]["names"])
        self.k = L / length * size                              # game units per metre
        self.o = np.array([(nose or at)[0], 0, (nose or at)[1]], float)
        self.res = res or max(.0028, length / 3300)
        self.skins, self.parts, self.place, self.geo, self.look = {}, [], {}, {}, {}
        self.base = dict(top="#5b6165", camo=[], soft=.03, under="#8d979c", low=.22, wave=0.0, finish="paint", rough=.62, wear=.35, dirt=.35, fade=.35, chip="#8f9292", primer=None, tone=.05, joint=.6, wobble=.0, coat=.0, spec=.2)
        self.special, self.show, self.tools, self.solids, self.how, self.lifted, self.foot = {}, {}, {}, {}, {}, False, None

    # ---- parts and bones
    def u(self, p):
        """metres -> game units, for a Part or a point"""
        return p.scale(self.k).move(self.o) if isinstance(p, Part) else np.asarray(p, float) * self.k + self.o

    def add(self, part, label="body", bone=None, both=False):
        """own part in metres, already in its place; both: also mirrored to the right side"""
        if both:
            m = part.mirror("y")
            m.mats = [side_name(q) for q in m.mats]
            b2 = {"L": "R", "R": "L"}
            part = [(part, bone), (m, swap_bone(bone))]
        else:
            part = [(part, bone)]
        for p, b in part:
            self.parts.append((p, label, b or self.body))
        return self

    def bone(self, name, x, y=0.0, z=0.0):
        """places a bone of the rig (metres)"""
        self.place[name] = (x, y, z)
        return self

    # ---- paint orders; they are carried out in done()
    def scheme(self, where=None, **kw):
        """paint of the whole plane or of one surface. top, under: colours (under=None: the same all over); camo: [(colour, pattern[, soft edge]), ...]; low: how far up the body the under colour reaches (0..1 of the half
        girth from the belly, or [(x, z), ...]); wave: metres the border wanders; finish: paint, metal, cloth; wear, dirt, fade 0..1; chip, primer: colours under the paint"""
        if where is None:
            self.base.update(kw)
        else:
            self.special.setdefault(where, {}).update(kw)
        return self

    def on(self, where, stage, fn, side=None):
        """fn(skin) is called when that stage of painting is reached: lines, zones, marks, stains, last"""
        n = 0
        for k, s in self.skins.items():
            if (k == where or k.startswith(where + ".")) and (side in (None, "both") or s.side in (None, side)):
                s.do.setdefault(stage, []).append(fn)
                n += 1
        if not n:
            raise KeyError("no surface '%s'; there are: %s" % (where, ", ".join(self.skins)))
        return self

    def mark(self, art, where, x=None, y=None, z=None, c=None, b=None, size=.8, side="both", turn=0.0, worn=.12, flip=False, rough=None):
        """paints a drawing (an Art, or the name of an insignia) on a surface. Body: x, z (or b = metres over the skin from the top line); wing: y and x or chord fraction c; fin: z and x or c.
        size: height in metres. Words read from left to right on both sides; flip: mirror the drawing on the right side (nose art that must look forward)"""
        a = insignia(art) if isinstance(art, str) else art

        def fn(s):
            for q in (("l", "r") if s.role == "hull" else (s.side,)):
                if side in ("both", q):
                    d = s.spot(q, size, a.w, x, y, z, c, b, turn if q == "l" else -turn)
                    if d:
                        U = -d[0] if flip and q == "r" else d[0]
                        s.sheet.mark(a, U, d[1], size, d[2], rough, worn)
        return self.on(where, "marks", fn, None if side == "both" else side)

    def band(self, where, color, u0=-1e9, u1=1e9, f0=0.0, f1=1.0, side=None, stage="marks", rough=None, metal=0.0, soft=0.0):
        """fills a field: u0..u1 metres along (x of a body, y of a wing, z of a fin), f0..f1 across (0 top line or leading edge, 1 belly or trailing edge)"""
        def fn(s):
            A, F = s.nat()
            r = s.sheet.res
            w = s.geo.girth(A) if s.role == "hull" else np.maximum(s.geo.plan(A)[1], .02)
            k = np.clip(np.minimum(np.minimum(A - u0, u1 - A), np.minimum(F - f0 if f0 > 0 else 9, f1 - F if f1 < 1 else 9) * w) / max(r, soft) + .5, 0, 1)
            s.sheet.fill(color, rough or self.get(s)["rough"], metal, k)
        return self.on(where, stage, fn, side)

    def zone(self, where, kind, color, u0=-1e9, u1=1e9, f0=0.0, f1=1.0, side=None, **kw):
        """a field made of another material before the markings: kind cloth, ply (varnished plywood), metal, paint"""
        def fn(s):
            A, F = s.nat()
            m = ((A >= u0) & (A <= u1) & (F >= f0 - 1e-6) & (F <= f1 + 1e-6)).astype(np.float32)
            sh = s.sheet
            if kind == "ply":
                n = sh.noise(.5, .006, 31, 3) * .6 + sh.noise(.9, .05, 32, 2) * .4
                c = rgb(color)[None, None] * (.55 + .9 * n)[..., None]
                sh.fill(np.clip(c, 0, 1).astype(np.float32), .38, 0, m)
            elif kind == "metal":
                n = sh.noise(.4, .004, 33, 2)
                sh.fill(np.clip(rgb(color)[None, None] * (.9 + .2 * n)[..., None], 0, 1).astype(np.float32), kw.get("rough", .33), 1.0, m)
            else:
                sh.fill(color, kw.get("rough", .62), 0, m)
        return self.on(where, "zones", fn, side)

    def panels(self, where, us, fs, rivets=.034, r=.0028, tone=None, line=.0045, skip=(), brick=False, seams=True, inner=True, high=.3):
        """sheet metal: joints at the stations us and at the fractions fs (for every bay the same list, or one list per bay), rows of rivets beside them, and every sheet in its own tone.
        skip: numbers of bays without joints; inner: more rows of rivets inside the sheets"""
        us = sorted(us)
        big = max(1, self.res / .0031)
        rivets, r, line = rivets * big, r * big ** .8, line * big ** .8

        def fn(s):
            sh, rg, tn = s.sheet, np.random.default_rng(self.seed + len(s.key)), self.get(s)["tone"] if tone is None else tone
            for i, (u0, u1) in enumerate(zip(us[:-1], us[1:])):
                q = fs[i] if hasattr(fs[0], "__len__") else fs
                for sd in s.sides():
                    for j, (f0, f1) in enumerate(zip(q[:-1], q[1:])):
                        a = s.run((u0 + u1) / 2, f0, (u0 + u1) / 2, f1, sd, 5)
                        win = sh.win(min(u0, u1), max(u0, u1), *sorted((s.pt([u0, u1, (u0 + u1) / 2], f0, sd)[:, 1].tolist() + s.pt([u0, u1, (u0 + u1) / 2], f1, sd)[:, 1].tolist()))[::5])
                        if win and tn:
                            A, F = s.nat(win)
                            m = ((A >= u0) & (A < u1) & (F >= f0) & (F < f1)).astype(np.float32)
                            sh.tone(m, win, rg.normal(0, tn), rg.normal(0, tn * .8))
                        if i in skip:
                            continue
                        e = .013 / (s.geo.girth(u0) if s.role == "hull" else max(float(s.geo.plan(u0)[1]), .05))
                        if rivets:
                            for u in ((u0 + .013, u1 - .013) if seams else ()):
                                sh.rivets(s.run(u, f0 + e, u, f1 - e, sd), rivets, r, high)
                            for f in (f0 + e, f1 - e):
                                sh.rivets(s.run(u0 + .013, f, u1 - .013, f, sd), rivets, r, high)
                            if inner:
                                m = max(1, int(round((u1 - u0) / .24)))
                                for k in range(1, m):
                                    u = u0 + (u1 - u0) * k / m
                                    sh.rivets(s.run(u, f0 + e, u, f1 - e, sd), rivets, r, high * .7, .14)
                for u in (u0, u1):
                    for sd in s.sides():
                        if i not in skip:
                            sh.line(s.run(u, q[0], u, q[-1], sd, 60), line)
                for f in q:
                    for sd in s.sides():
                        if i not in skip and not (s.role == "hull" and f in (0,) and sd < 0):
                            sh.line(s.run(u0, f, u1, f, sd), line)
        return self.on(where, "lines", fn)

    def lines(self, where, runs, rivets=0, width=.0045, side=None, screws=0, r=.0028):
        """single joints: runs = [[(u, f), (u, f), ...], ...]; rivets or screws: distance between them on both sides of the joint"""
        big = max(1, self.res / .0031)
        rivets, screws, r, width = rivets * big, screws * big, r * big ** .8, width * big ** .8
        def fn(s):
            for sd in s.sides():
                if s.role == "hull" and side and side != ("l" if sd > 0 else "r"):
                    continue
                for q in runs:
                    p = np.concatenate([s.run(*a, *b, sd, 16) for a, b in zip(q[:-1], q[1:])])
                    s.sheet.line(p, width)
                    for step, rr, h in ((rivets, r, .3), (screws, .006, -.4)):
                        if step:
                            d = np.gradient(p, axis=0)
                            n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
                            for g in (-.014, .014):
                                s.sheet.rivets(p + n * g, step, rr, h)
        return self.on(where, "lines", fn, side if side else None)

    def hatch(self, where, u, f, w, h, round=.3, side=None, screws=.07, color=None, line=.0045):
        """access door w metres along and h across with round corners (round: 0..1) and fasteners"""
        line = line * max(1, self.res / .0031) ** .8
        def fn(s):
            for sd in s.sides():
                if s.role == "hull" and side and side != ("l" if sd > 0 else "r"):
                    continue
                c = s.pt(u, f, sd)
                R = min(w, h) / 2 * round
                q = np.concatenate([np.array([[w / 2 - R, h / 2 - R]]) * k + R * np.stack([np.cos(t), np.sin(t)], 1) for k, t in (((1, 1), np.linspace(0, np.pi / 2, 9)), ((-1, 1), np.linspace(np.pi / 2, np.pi, 9)), ((-1, -1), np.linspace(np.pi, 1.5 * np.pi, 9)), ((1, -1), np.linspace(1.5 * np.pi, 2 * np.pi, 9)))])
                q = np.concatenate([q, q[:1]])
                win = s.sheet.win(c[0] - w, c[0] + w, c[1] - h, c[1] + h)
                if win is None:
                    continue
                A, B = s.sheet.axes(win)
                k = np.clip(.5 - rect(w, h, c, R)(A, B) / s.sheet.res, 0, 1).astype(np.float32)
                if color:
                    s.sheet.fill(color, .6, 0, k, win)
                else:
                    s.sheet.tone(k, win, np.random.default_rng(int(abs(u * 100) + f * 100)).normal(0, .06))
                s.sheet.line(c + q, line)
                if screws:
                    s.sheet.rivets(c + q * (1 - .024 / np.array([w, h])), screws, .005, -.4, .35)
        return self.on(where, "lines", fn, side)

    def cloth(self, where, ribs, f0=0.0, f1=1.0, u0=-1e9, u1=1e9, width=.04, high=.5, stitch=True, along=()):
        """fabric: tapes over the ribs (stations) and over the lengthwise members along = [fractions], with stitching; the cloth between them sinks a little"""
        def fn(s):
            sh = s.sheet
            for sd in s.sides():
                for u in ribs:
                    q = s.run(u, f0, u, f1, sd)
                    sh.tape(q, width, high)
                    if stitch:
                        sh.rivets(q, .075, .004, high + .25, .2)
                for f in along:
                    sh.tape(s.run(max(u0, sh.a0), f, min(u1, sh.a1), f, sd, 60), width * .7, high)
            r = np.sort(np.asarray(ribs, float))
            if len(r) > 1:
                A, F = s.nat()
                i = np.interp(A, r, np.arange(len(r)))
                m = ((A > r[0]) & (A < r[-1]) & (F > f0) & (F < f1))
                sh.hi -= (np.sin(np.pi * (i % 1)) ** 2 * m * np.clip((F - f0) / .1, 0, 1) * np.clip((f1 - F) / .1, 0, 1) * .35).astype(np.float32)
        return self.on(where, "lines", fn)

    def smoke(self, where, u, f, length=1.6, w0=.05, w1=.2, rise=0.0, strength=.7, color="#1d1916", light=None, side=None, stage="stains", seed=0):
        """soot, exhaust or oil carried backwards by the air from a place (u, f); rise: metres it drifts towards the top line or the root"""
        def fn(s):
            for sd in s.sides():
                if s.role == "hull" and side and side != ("l" if sd > 0 else "r"):
                    continue
                p = s.pt(u, f, sd)
                e = p + ((-length, -rise * sd) if s.role == "hull" else (-rise, -length))
                s.sheet.plume(p, e, w0, w1, strength, color, seed + len(s.key), light=light)
        return self.on(where, stage, fn, side)

    def leak(self, where, places, length=.5, w=.012, color="#17120d", strength=.6, side=None, down=.25):
        """thin runs of oil or fuel from places [(u, f), ...]"""
        def fn(s):
            rg = np.random.default_rng(self.seed + 5)
            for sd in s.sides():
                if s.role == "hull" and side and side != ("l" if sd > 0 else "r"):
                    continue
                for u, f in places:
                    p, L = s.pt(u, f, sd), length * rg.uniform(.5, 1.3)
                    s.sheet.plume(p, p + ((-L, L * down * sd * rg.uniform(.3, 1.5)) if s.role == "hull" else (rg.uniform(-.03, .03), -L)), w, w * 1.6, strength * rg.uniform(.5, 1), color, int(rg.integers(1e6)), streaky=.4)
        return self.on(where, "stains", fn, side)

    def chips(self, where, runs, width=.08, amount=.5, side=None, size=.012):
        """worn paint along lines [[(u, f), (u, f)], ...]"""
        def fn(s):
            o = self.get(s)
            for sd in s.sides():
                if s.role == "hull" and side and side != ("l" if sd > 0 else "r"):
                    continue
                for q in runs:
                    p = np.concatenate([s.run(*a, *b, sd, 16) for a, b in zip(q[:-1], q[1:])])
                    s.sheet.chips(s.sheet.near(p, width), amount, o["chip"], size=size, seed=len(s.key) + int(abs(q[0][0]) * 10), primer=o["primer"])
        return self.on(where, "last", fn, side)

    def get(self, s):
        o = dict(self.base)
        for k, v in self.special.items():
            if s.key == k or s.key.startswith(k + "."):
                o.update(v)
        return o

    def _paint(self, s):
        o, sh = self.get(s), s.sheet
        run = lambda st: [fn(s) for fn in s.do.get(st, [])]
        m = 1.0 if o["finish"] == "metal" else 0.0
        if s.role == "under":
            sh.fill(o["under"] or o["top"], o["rough"], m)
            if o.get("wrap", .012) and not m:                   # the upper colours reach round the edge
                A, F = s.nat()
                sh.fill(o["top"], o["rough"], 0, np.clip((o.get("wrap", .012) - F) * 60 + .5, 0, 1))
        else:
            sh.fill(o["top"], o["rough"], m)
            if o["camo"]:
                sh.camo(o["camo"], o["soft"], rough=o["rough"])
            if s.role == "hull" and o["under"]:
                low = o["low"]
                if np.isscalar(low):
                    d = lambda A, B: np.abs(B) - (1 - low) * np.interp(A, s.geo.X, s.geo.G)
                else:
                    q = np.array(sorted(low))
                    d = lambda A, B: np.interp(A, q[:, 0], q[:, 1]) - s.geo.surf(*np.broadcast_arrays(A, B))[..., 2]
                w = o["wave"]
                k = sh.field(lambda A, B: d(A, B) + (waves(A, B, .5, 41) * w if w else 0), 5)
                k = np.clip(k / max(o["soft"], sh.res) + .5, 0, 1)
                sh.fill(o["under"], o["rough"], m, k * k * (3 - 2 * k))
        if m:
            sh.col *= (1 + (sh.noise(.004, .35, 51, 2) - .5) * .06)[..., None]
            sh.rough += (sh.noise(.5, .5, 52, 3) - .5) * .12
        run("zones")
        run("lines")
        run("marks")
        sh.age(o["fade"], o["dirt"], "a" if s.role in ("hull",) else "b", seed=len(s.key))
        sh.joints(o["joint"], halo=.2 + .5 * o["dirt"])
        run("stains")
        if s.role in ("top", "under") and o["wear"] and not m:
            u = np.linspace(s.geo.y0, s.geo.y1, 60)
            sh.chips(sh.near(s.pt(u, .002), .035), o["wear"], o["chip"], size=.011, seed=3, primer=o["primer"], stretch=(1, .3))
        run("last")
        np.clip(sh.rough, .12, .95, out=sh.rough)
        return sh.material(self.name + "." + s.key, depth=.0085 * self.k / 5.4, wobble=o["wobble"], coat=o["coat"], spec=o["spec"])

    # ---- surfaces
    def hull(self, key, rows, y=0.0, both=False, seg=64, nx=100, extra=(), caps=(True, True), cap=DARK, part=True, bone=None):
        """a painted streamlined body (see Hull); both: mirrored to the other side with the same paint. Returns the Hull; the mesh can still be cut (cut)"""
        g = Hull(rows, y)
        s = self.skins[key] = Skin(key, g, None, self.res, seed=self.seed + len(self.skins))
        self.geo[key] = g
        if y:
            s.sheet.plan = lambda A, B: (A, B + y)              # camouflage runs on from the wing
        kw = dict(seg=seg, nx=nx, extra=extra, caps=caps, cap=cap)
        self.how[key] = dict(kw=kw, both=both, bone=bone)
        if part:
            self.look[key] = [g.mesh(s.sheet, self.name + "." + key, **kw), key, bone or self.body, both]
        return g

    def fuselage(self, rows, **kw):
        return self.hull("fuselage", rows, **kw)

    def cut(self, key, tool):
        """takes a closed part (metres) out of a surface; the hole gets the tool's material"""
        self.tools.setdefault(key, []).append(tool)
        return self

    def wing(self, key, rows, foil=("2213", "2209"), flaps=(), step=.32, both=True, bones=None, gap=.009, ends=(True, True), sides="lr", **kw):
        """wing or tailplane, left half given, right half mirrored. flaps: movable parts (name, y inner, y outer, hinge, degrees up[, bone[, y where a balance horn begins]]);
        hinge = chord fraction or (x inner, x outer).
        Names of its paint: key.top.l, key.top.r, key.bot.l, key.bot.r. Returns the Wing"""
        w = Wing(rows, foil, **kw)
        self.geo[key] = w
        for sd in ("l", "r") if both else ("l",):
            for up in (True, False):
                k = "%s.%s.%s" % (key, "top" if up else "bot", sd)
                self.skins[k] = Skin(k, w, sd, self.res, up, self.seed + len(self.skins))
        sh = (self.skins[key + ".top.l"].sheet, self.skins[key + ".bot.l"].sheet)
        if "fuselage" in self.geo:                              # the camouflage of the body runs on over the wing
            I = self.root(key, .4)
            if I is not None:
                k = float(self.geo["fuselage"].arc(I[0], I[2])[0]) - I[1]
                for sd, q in (("l", 1), ("r", -1)):
                    if key + ".top." + sd in self.skins:
                        self.skins[key + ".top." + sd].sheet.plan = lambda A, B, q=q: (B, (A + k) * q)
        mt = ("%s.%s.top.l" % (self.name, key), "%s.%s.bot.l" % (self.name, key))
        self._pieces(key, w, sh, mt, flaps, step, gap, both, ends)
        return w

    def fin(self, key, rows, foil="0009", y=0.0, flaps=(), step=.2, both=False, gap=.009, ends=(True, True), **kw):
        """upright tail; rows (z, x of the leading edge, chord[, y offset]). flaps as for wing: ("rudder", z low, z high, hinge, degrees, "Rudder", z of the horn). both: twin fins at y and -y. Paint: key.l, key.r"""
        w = Wing(rows, foil, upright=True, y=y, **kw)
        self.geo[key] = w
        for sd in ("l", "r"):
            s = self.skins[key + "." + sd] = Skin(key + "." + sd, w, sd, self.res, sd == "l", self.seed + len(self.skins))
            if "fuselage" in self.geo and not both:
                s.sheet.plan = lambda A, B, z=float(self.geo["fuselage"].top(w.plan(w.y0 + .3)[0] - .4)): (B, A - z)
        self._pieces(key, w, (self.skins[key + ".l"].sheet, self.skins[key + ".r"].sheet), (self.name + "." + key + ".l", self.name + "." + key + ".r"), flaps, step, gap, both, ends)
        return w

    def root(self, key, c=.4, up=True, hull="fuselage"):
        """point where the surface of a wing comes out of the body at the chord fraction c, or None"""
        w, h = self.geo[key], self.geo[hull]
        u = np.linspace(w.y0, w.y1, 300)
        q = w.surf(u, c, up)
        i = np.nonzero(np.abs(q[:, 1] - h.y) < h.half(q[:, 0], q[:, 2]))[0]
        return q[min(i[-1] + 1, 299)] if len(i) else None

    def well(self, key, outline, lo, hi, mat="paint #7d8b6b wear=.3 dirt=.5 streak=0", skin=.014):
        """opening in the underside of a wing: outline [(x, y), ...], from below lo up to hi, but always skin metres under the upper side"""
        w, o = self.geo[key], np.asarray(outline, float)
        c = o.mean(0)
        k = np.linspace(1, 0, 7)[:, None, None]
        Q = c + (o - c)[None] * k
        z = np.minimum(w.surf(Q[..., 1], np.clip(w.frac(Q[..., 1], Q[..., 0]), 0, 1), True)[..., 2] - skin, hi)
        T = np.concatenate([np.concatenate([Q, np.full(Q.shape[:2] + (1,), lo)], -1)[::-1], np.concatenate([Q, z[..., None]], -1)])
        T[len(k)] = T[len(k)]
        p = grid(T, wrap=True, mat=mat, smooth=False).weld(1e-6)
        return self.cut(key, outward(p, (*c, (lo + min(hi, z.max())) / 2)))

    def _pieces(self, key, w, sh, mt, flaps, step, gap, both, ends):
        fl = []
        for f in flaps:
            f = list(f) + [None] * (7 - len(f))
            h = f[3] if np.isscalar(f[3]) else (f[3][0], f[3][1], f[1], f[2])
            fl.append((f[0], max(f[1], w.y0), min(f[2], w.y1), h, f[4] or 0, f[5], f[6] if f[6] is not None else 1e9))
        cuts = np.unique([w.y0, w.y1] + [v for f in fl for v in (f[1], f[2], min(f[6], f[2]))])
        out = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 1e-4:
                continue
            ys = w.stations(a, b, step)
            f = next((f for f in fl if f[1] <= a + 1e-6 and f[2] >= b - 1e-6), None)
            if f is None:
                out.append(w.solid(ys, sh, mt, ends=(a > w.y0 + 1e-6 or ends[0], b < w.y1 - 1e-6 or ends[1])))
            elif a < f[6] - 1e-6:
                out.append(w.solid(ys, sh, mt, 0, np.maximum(w.hinge(f[3], ys), .02)))
        self.solids[key] = out
        self.look[key] = [join(out), key, self.body, both]
        for name, a, b, h, up, bone, horn in fl:
            a2, b2 = (a + gap if a > w.y0 + 1e-6 else a), (b - gap if b < w.y1 - 1e-6 else b)
            m = min(b2, horn + gap)
            ys = w.stations(a2, m, step)
            c0 = np.minimum(w.hinge(h, ys) + gap / np.maximum(w.plan(ys)[1], .02), .97)
            p = w.solid(ys, sh, mt, c0, 1.0, nose=.75)
            if m < b2 - 1e-6:                                   # balance that reaches to the leading edge
                p = p + w.solid(w.stations(m, b2, step), sh, mt)
            q0, q1 = ((w.surf(ys[i], c0[i], True) + w.surf(ys[i], c0[i], False)) / 2 for i in (0, -1))
            if up:
                p = p.rot(q1 - q0, up, about=q0)
            if bone:
                self.bone(bone, *((q0 + q1) / 2))
            self.look[key + "." + name] = [p, key, bone or self.body, both]

    # ---- the big parts
    def prop(self, x, y=0.0, z=0.0, bone="Propeller", both=False, tilt=0.0, **kw):
        """propeller (see propeller) with its blades in the plane x, on its bone"""
        for s in ((1, -1) if both else (1,)):
            b = bone if s > 0 else swap_bone(bone)
            self.bone(b, x, s * y, z)
            if "FX_" + b in RIG_FX:
                self.bone("FX_" + b, x, s * y, z)
            self.add(propeller(**{"fine": self.fine, **kw, "angle": kw.get("angle", 12) + (0 if s > 0 else 37)}).rot("y", tilt).move(x, s * y, z), "propeller", b)
        return self

    def fillet(self, key, r=(.03, .22), tail=0.0, rise=0.0, hull="fuselage", n=30, m=9, reach=1.6, power=1.4, under=True, low=None):
        """smooth joint between a wing or fin (key) and the body. r: radius at the leading and at the trailing edge; tail: metres it runs on behind the trailing edge, rise: how much it climbs there;
        under: also below the wing, low: radius at the leading edge there"""
        w, h = self.geo[key], self.geo[hull]
        us = np.linspace(w.y0, min(w.y1, w.y0 + reach), 200)
        k = np.linspace(0, 1, m)
        for up in (True, False) if under and not w.upright else (True,):
            s = -1 if up and not w.upright else 1
            r0 = r[0] if up or low is None else low
            rows, uv, last = [], [], None

            def curve(W, I, H, nw, nh, y):
                q = (1 - k)[:, None] ** 2 * W + (2 * k * (1 - k))[:, None] * I + k[:, None] ** 2 * H
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                q[0] -= nw * .003
                q[-1] -= nh * .003
                rows.append(q)
                uv.append(np.stack([y - d, q[:, 0]], 1))

            for c in 1 - np.cos(np.linspace(0, np.pi / 2, n)):
                q = w.surf(us, c, up)
                e = np.abs(q[:, 1] - h.y) - h.half(q[:, 0], q[:, 2])
                i = np.nonzero(e < 0)[0]
                if not len(i) or i[-1] + 1 >= len(us):
                    continue
                i = i[-1]
                u = us[i] + (us[i + 1] - us[i]) * -e[i] / max(e[i + 1] - e[i], 1e-9)
                R = r0 + (r[1] - r0) * c ** power
                W, I = w.surf(u + R, c, up), w.surf(u, c, up)
                b = float(h.arc(I[0], I[2])[0])
                curve(W, I, h.surf(I[0], b + s * R), w.normal(u + R, c, up), h.normal(I[0], b + s * R), u + R)
                last = (u, R, W, I)
            if tail and last:                                   # its outline swings from the trailing edge into the side of the body
                u, R, W, I = last
                for a in np.linspace(0, np.pi / 2, 14)[1:]:
                    q, g = 1 - math.cos(a), max(1 - math.sin(a), .012)
                    x, z = I[0] - tail * q, I[2] + rise * q
                    b = float(h.arc(x, z)[0])
                    J = h.surf(x, b)
                    v = (W - I) * g
                    curve(J + np.array([0, v[1], v[2]]), J, h.surf(x, b + s * R * g), np.zeros(3), h.normal(x, b + s * R * g), u + R * g)
            G, U = np.stack(rows), np.stack(uv)
            tl = key + (".l" if w.upright else ".top.l" if up else ".bot.l")
            x = G[:, :, 0].mean()
            c = np.array([x, h.y, h.mid(x) + (0 if w.upright else -9 if up else 9)])
            self.look[key + ".fillet" + str(up)] = [outward(grid(G, mat=self.name + "." + tl, uv=self.skins[tl].sheet.uv(U[..., 0], U[..., 1])), c), key, self.body, True]
        return self

    def bulge(self, key, u, f, l, w, h, nose=.35, flat=0.0, side="both", n=9, seg=28):
        """teardrop blister on a surface in the same paint: l long, w wide, h high; nose: where its highest place lies; flat: part of the top that is flat"""
        s = self.skins[key]
        c = s.pt(u, f)
        a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        o = np.stack([np.where(np.cos(a) > 0, nose, 1 - nose) * np.cos(a) * l, np.sin(a) * w / 2], 1)
        if s.role in ("top", "under"):
            o = o[:, ::-1]
        k = np.linspace(1, 0, n)
        q = np.clip((k - flat) / (1 - flat), 0, 1)
        z = h * (1 - q * q) ** 1.6
        A = c + o[None] * k[:, None, None]
        P, N = s.space(A[..., 0], A[..., 1])
        P = P + N * (z[:, None, None] - .002 * (k == 1)[:, None, None])
        uv = np.concatenate([A, A[:, :1]], 1)
        m = P.reshape(-1, 3).mean(0) - N.reshape(-1, 3).mean(0)
        p = outward(grid(P, wrap=True, mat=self.name + "." + key, uv=s.sheet.uv(uv[..., 0], uv[..., 1])), m)
        self._sided(p, key, side)
        return self

    def patch(self, key, u, f, l, w, mat=None, lift=.006, round=.4, side="both", frame=None, fw=.016, ft=.007, n=5, seg=24, label=None):
        """plate, window or door lying on a surface: l metres along the body or wing chord, w across. frame: material of a rim round it"""
        s = self.skins[key]
        c = s.pt(u, f)
        o = ring(seg, 1.0, k=2 / max(1 - (1 - round), .05) if round < 1 else 2) * (l / 2, w / 2)
        if s.role in ("top", "under"):
            o = o[:, ::-1]
        k = np.linspace(1, 0, n)
        A = c + o[None] * k[:, None, None]
        P, N = s.space(A[..., 0], A[..., 1])
        P = P + N * np.where(k == 1, -.002, lift)[:, None, None]
        P = np.concatenate([P[:1], P[:1] + N[:1] * (lift + .002), P[1:]])
        m = P.reshape(-1, 3).mean(0) - N.reshape(-1, 3).mean(0)
        p = outward(grid(P, wrap=True, mat=mat or GLASS), m)
        if frame:
            E, M = s.space(A[0, :, 0], A[0, :, 1])
            p = p + strip(E, M, fw, ft + lift, .003, frame, closed=True)
        self._sided(p, label or key, side)
        return self

    def _sided(self, p, label, side, bone=None):
        if side in ("both", "l"):
            self.add(p, label, bone, side == "both")
        else:
            m = p.mirror("y")
            m.mats = [side_name(q) for q in m.mats]
            self.add(m, label, bone)

    def exhausts(self, n, x, step, z, key="fuselage", l=.17, r=.028, out=.07, kind="fishtail", tilt=0.0, plate_=True, side="both", mat=BURNT, drop=0.0, both=False, seg=None):
        """a row of exhaust stubs on the side of a body: the first at x, the others step metres further back; tilt: degrees they point down; drop: how much lower every next one sits; seg: points round a pipe"""
        h, out_ = self.geo[key], []
        s = stub(l, r, out, kind, mat, seg=seg or (16 if self.fine > .8 else 9))
        for sd in ((1, -1) if side == "both" else (1,) if side == "l" else (-1,)):
            for i in range(n):
                p, N = h.at(x - i * step, z - i * drop, sd)
                q = s if sd > 0 else s.mirror("y")
                a = math.degrees(math.atan2(N[2], N[1] * sd))
                q = q.rot("y", tilt).rot("x", a * sd * .6)
                out_.append(q.move(*(p - N * .004)))
            if plate_:
                X = np.linspace(x + step * .6, x - (n - .35) * step, 14)
                Z = z - (x - X) / step * drop
                b = h.arc(X, Z)
                out_.append(strip(h.surf(X, b * sd), h.normal(X, b * sd), r * 3.6, .008, .01, "steel #3f3a35 rough=.7 tarnish=.5"))
        self.add(join(out_), "exhaust", both=both)
        return self

    def canopy(self, rows, sill, x0, x1, color=None, **kw):
        """glazed hood: rows as for a Hull, only what is above the sill is used (see hood). Returns the Hull, e.g. for a windscreen"""
        h = Hull(rows)
        self.add(hood(h, sill, x0, x1, frame="paint %s wear=.35 dirt=.2 streak=0" % (color or self.base["top"]), **kw), "canopy")
        return h

    def cockpit(self, x0, x1, w, floor=-.35, key="fuselage", w0=None, color="#6f7a5c", round=.14, seat_at=None, crew="raf", crew_kw={}, column="spade", panel=True, sight=True, rest=True, rim="metal", rim_w=.03, console=True,
                facing=1, ribs=.16, dash_h=None, lean=0.0, belts=True, detail=None):
        """open cockpit from x0 (rear) to x1 (front), w half width in front, w0 at the rear; cuts the body and fits floor, ribs, consoles, instrument panel, seat, stick, pilot and headrest.
        seat_at: (x, z) of the hips, or a list [(x, z, y), ...] for more seats side by side or in a row; detail: share of the triangles of the crew; crew: style of the pilot or None; rim: metal, leather or None; facing -1: looks backwards"""
        h = self.geo[key]
        detail = detail or (1 if self.fine > .8 else self.fine * .3)
        w0 = w if w0 is None else w0
        o = np.array([(x1, -w), (x1, w), (x0, w0), (x0, -w0)], float)
        m = "paint %s wear=.35 dirt=.35 streak=0" % color
        top = float(max(h.top(x0), h.top(x1), h.top((x0 + x1) / 2))) + .3
        tool = prism(o, floor, top, m, round=round)
        self.cut(key, tool)
        out = []
        q = tool.v[:len(tool.v) // 2][:, :2]                    # outline of the opening
        E, N = h.over(q[:, 0], q[:, 1])
        if rim == "leather":
            out.append(tube(E + N * .004, .020, 10, "leather #3a2519 wear=.5", closed=True))
        elif rim:
            out.append(strip(E, N, rim_w, .007, .004, "paint %s wear=.4 dirt=.2 streak=0" % (self.base["top"] if rim == "metal" else rim), closed=True))
        side = lambda x: w0 + (w - w0) * (x - x0) / (x1 - x0)
        sill = lambda x, y: float(h.over(x, y)[0][0, 2])
        if ribs:
            for x in np.arange(x0 + ribs * .6, x1 - ribs * .4, ribs):
                y = side(x)
                z = sill(x, y) - .03
                out += [box(.022, .022, z - floor, m, .004).move(x, s * (y - .010), (z + floor) / 2) for s in (-1, 1)]
            for z in (.36, .74):
                P = [np.array([x, side(x) - .012, floor + (sill(x, side(x)) - floor) * z]) for x in np.linspace(x0 + .06, x1 - .06, 6)]
                r = tube(P, .010, 6, m)
                out += [r, r.mirror("y")]
        S = seat_at or ((x0 + x1) / 2 - .12, floor + .20)
        S = [(*q, 0.0)[:3] for q in (S if hasattr(S[0], "__len__") else [S])]
        X, Z, _ = S[0]
        zs = sill((x0 + x1) / 2, side((x0 + x1) / 2))
        if console:
            y = side(X) - .055
            for s in (-1, 1):
                out.append(box(min(.55, x1 - x0 - .1), .09, .10, "paint #33362f wear=.4", .008).move(X + .12, s * y, zs - .20))
                out += [cyl(.012, .012, 8, "paint %s" % c).move(X + dx, s * y, zs - .15) for dx, c in ((.0, "#8e2a24"), (.07, "#1b1c1c"), (.14, "#b9a23a"), (.21, "#1b1c1c"), (.30, "#d0cec4"))]
            out += [box(.03, .012, .13, "steel", .003).rot("y", 18).move(X + .20, y - .01, zs - .09), ball(.017, "rubber", 10).move(X + .22, y - .01, zs - .02), cyl(.055, .02, 18, "rubber", "y").move(X + .02, y - .075, zs - .24)]
        if panel:
            H = dash_h or (sill(x1 - .05, 0) - floor) * .55
            d = dashboard(2 * side(x1 - .07) * .97, H, 3 if H > .3 else 2, sight=sight)
            out.append(d.rot("y", -6).move(x1 - .07, 0, sill(x1 - .05, 0) - H - .02))
        for X, Z, y in S:
            out.append(seat(min(.42, 2 * side(X) * .72), .60).rot("y", -lean).move(X, y, Z))
            if column:
                out.append(stick(column, .40).move(X + .38, y, floor + .02))
                out += [box(.03, .10, .13, "steel", .006).move(X + .74, y + s * .12, floor + .16) for s in (-1, 1)]
            if rest:
                b = plate([(-.16, 0), (.16, 0), (.15, .30), (.09, .42), (-.09, .42), (-.15, .30)], .012, m, plane="yz", bevel=.002)
                out += [b.rot("y", -4).move(X - .24, y, Z + .42), box(.05, .15, .12, "leather #2f2118", .02).move(X - .20, y, Z + .76)]
        P = join(out) if self.fine > .8 else lod(join(out), .6)
        if facing < 0:
            P = P.rot("z", 180, about=((x0 + x1) / 2, 0, 0))
        self.add(P, "cockpit")
        if crew:
            c = airman(crew, floor > Z - .28 or detail < 1, detail, **crew_kw).rot("y", -lean)
            c = join([c.move(X, y, Z) for X, Z, y in S])
            self.add(c if facing > 0 else c.rot("z", 180, about=((x0 + x1) / 2, 0, 0)), "crew")
        return self

    def gear(self, pivot, l, d=.62, w=.18, lean=None, rake=0.0, side=1, off=.13, fold="out", door=None, door_y=None, color="#8d979c", leg=.040, style="disc", hub="#8d9698", fork=False, scissors=1, bones=("LandingGearLeft", "WheelLeft"), axle=True, spin_tilt=8.0, spats=None, well=None, well_mat="paint #7d8b6b wear=.3 dirt=.5 streak=0", stand=True):
        """main gear, built hanging down; the right one is mirrored. pivot: (x, y, z); l: from the pivot to the axle; lean: degrees the foot leans outwards, rake: forwards; the game turns the leg by 82 degrees, so it lies flat in the wing with the defaults: -8 when it folds inwards, 9 outwards (+ the dihedral);
        side: wheel outside (1) or inside (-1) of the leg, off metres beside it; fold: 'out' (Spitfire), 'in' (most; the two bones change places because the game folds outwards), 'fixed'.
        door: outline [(x, z), ...] of the cover on the leg, z = 0 at the pivot and negative downwards; it lies on the side that is the underside when folded. stand: False for machines with a nose wheel; spats: (length, chord of the leg fairing) with fold='fixed'.
        well: (surface, height of its roof above the folded wheel) cuts the open well for leg and wheel"""
        m, s = "paint %s wear=.4 dirt=.4 streak=0" % color, side
        lean = {"in": -8.0, "out": 9.0}.get(fold, 0.0) if lean is None else lean
        out = [cyl(leg * 1.35, .16, 18, m, "y", .01).move(0, -.08, 0), lathe([(leg * 1.0, 0), (leg * 1.02, -l * .52), (leg * 1.18, -l * .525), (leg * 1.18, -l * .58), (leg * .9, -l * .585)][::-1], 18, m)]
        out.append(cyl(leg * .70, l * .36, 16, "steel #c9ccce rough=.18 wear=.1", "z").move(0, 0, -l * .92))
        out.append(cyl(leg * 1.0, .12, 18, m, "z", .01).move(0, 0, -l - .04))
        if fork:
            y = w / 2 + .035
            out += [tube(path([(0, 0, -l + d * .56), (0, k * y * .7, -l + d * .54), (0, k * y, -l + d * .40), (0, k * y, -l)], 14), leg * .62, 10, m) for k in (1, -1)] + [cyl(.018, 2 * y + .04, 12, "steel", "y").move(0, -y - .02, -l)]
            off = 0
        else:
            out.append(cyl(leg * .62, off, 14, "steel", "y").move(0, 0 if s > 0 else -off, -l))
        if scissors:
            k = scissors
            for a, b in (((.0, -l * .56), (.13, -l * .74)), ((.13, -l * .74), (.0, -l * .93))):
                out.append(strut((k * (a[0] + leg), 0, a[1]), (k * (b[0] + leg * .6), 0, b[1]), .05, .45, m, None, up=(0, 1, 0)))
            out.append(cyl(.010, .06, 8, "steel", "y").move(k * (.13 + leg * .6), -.03, -l * .74))
        out.append(tube(path([(-leg * 1.1, .01, -.04), (-leg * 1.3, .012, -l * .4), (-leg * 1.6, .015, -l * .75), (-leg * .8, s * off * .5, -l * .97)], 14), .007, 6, "rubber"))
        inner = 1 if fold == "in" else -1
        if door is not None:
            y = inner * (leg * 1.35 + .02) if door_y is None else door_y
            p = plate(door, .012, m, plane="xz", bevel=.003).move(0, y, 0)
            q = plate([(x * .72, z * .9 - .03) for x, z in door], .008, "paint #7d8b6b wear=.3 streak=0", plane="xz", bevel=.002).move(0, y - inner * .010, 0)
            out += [p, q] + [box(.03, abs(y), .03, m, .004).move(0, y / 2, -l * k) for k in (.15, .5)]
        P = join(out).rot("y", -rake).rot("x", lean).move(*pivot)
        g, wb = bones if fold != "in" else (swap_bone(bones[0]), swap_bone(bones[1]))   # the wheel must stay the child of its leg
        if fold == "fixed":
            g = wb = None
        else:
            self.bone(g, *pivot)
            self.bone(swap_bone(g), pivot[0], -pivot[1], pivot[2])
        self.add(P, "gear", g, True)
        c = np.array([[0, s * off, -l]], float)
        c = Part(c, [(0, 0, 0)]).rot("y", -rake).rot("x", lean).move(*pivot).v[0]
        if wb:
            self.bone(wb, *c)
            self.bone(swap_bone(wb), c[0], -c[1], c[2])
        self.add(wheel(d, w, style, hub).rot("x", spin_tilt if fold != "fixed" else lean).move(*c), "wheel", wb, True)
        if spats:                                               # (length of the spat, chord of the fairing over the leg or 0)
            self.add(spat(d, w * 1.2, spats[0], color=color).rot("x", lean).move(*c), "gear", None, True)
            if spats[1]:
                self.add(strut(np.asarray(pivot, float) + (0, 0, .05), c + (0, 0, d * .28), spats[1], spats[2] if len(spats) > 2 else .30, m, None), "gear", None, True)
        self.foot = (c[0], c[2] - d / 2)
        if self.rig == "FighterA" and stand and not self.lifted:   # height at which the wheels touch the ground in the game's ground animations
            x, z = self.foot[0] * self.k + self.o[0], self.foot[1] * self.k
            self.o[2], self.lifted = 5.95 + (-.9 - 8.09 - .291 * x) / .957 - z, True
        if well:
            a = math.radians(-82 if fold == "in" else 81)
            v = c - np.asarray(pivot, float)
            e = np.array([v[0], v[1] * math.cos(a) - v[2] * math.sin(a), v[1] * math.sin(a) + v[2] * math.cos(a)]) + pivot   # wheel when folded
            q = np.linspace(0, 2 * np.pi, 36, endpoint=False)
            self.well(well[0], np.stack([e[0] + (d / 2 + .03) * np.cos(q), e[1] + (d / 2 + .03) * np.sin(q)], 1), e[2] - .6, e[2] + w / 2 + well[1], well_mat)
            n = np.array([-(e[1] - pivot[1]), e[0] - pivot[0]])
            n = n / np.linalg.norm(n) * leg * 2.4
            o = [(pivot[0] + n[0], pivot[1] - .06 + n[1]), (pivot[0] - n[0], pivot[1] - .06 + n[1]), (e[0] - n[0], e[1] - n[1]), (e[0] + n[0], e[1] - n[1])]
            self.well(well[0], o, e[2] - .7, min(pivot[2], e[2]) + leg * 1.6, well_mat)
        return c

    def mouth(self, key, lip=.02, depth=.5, mat=None, inside=DARK, rear=False, taper=.95, end=True, seg=64):
        """open end of a body (cowling, jet intake, nozzle): rounded lip and the duct behind it. The body must be made with caps=(rear, front) off there"""
        g = self.geo[key]
        x = g.x0 if rear else g.x1
        b = np.linspace(g.girth(x), -g.girth(x), seg, endpoint=False)
        m = mat or "paint %s wear=.4 dirt=.3 streak=0" % self.get(self.skins[key])["top"]
        O = g.surf(np.full(seg, x), b)
        p = rim(O, lip, depth, m, inside, not rear, taper, end=end)
        self.add(p, key, None, self.look[key][3])
        return self

    def bay(self, y, inner=None, c=(.12, .66), upper="upper", lower="lower", mat="ash #9a5d2c", chord=.10, thick=.34, shape="II", wires=True, double=.022, incidence=True, landing=True, r=.004, ends="steel wear=.4"):
        """one bay between two wings: struts at y (or (y above, y below)); inner: (y above, y below) where the wires end towards the middle. c: chord fractions of the spars; shape: II, N, I (one broad strut), V (one foot), X (none)"""
        yu, yl = (y, y) if np.isscalar(y) else y
        U, L = self.geo[upper], self.geo[lower]
        u, l = [U.surf(yu, k, False) for k in c], [L.surf(yl, k, True) for k in c]
        out = []
        if shape in ("II", "N"):
            out += [strut(a, b, chord, thick, mat, ends) for a, b in zip(l, u)]
            if shape == "N":
                out.append(strut(l[1], u[0], chord * .8, thick, mat, ends))
        elif shape == "V":
            f = L.surf(yl, sum(c) / 2, True)
            out += [strut(f + (d, 0, 0), b, chord, thick, mat, ends) for b, d in zip(u, (.03, -.03))]
        elif shape == "I":
            a, b = L.surf(yl, sum(c) / 2, True), U.surf(yu, sum(c) / 2, False)
            out.append(strut(a, b, abs(u[0][0] - u[1][0]) * .8, .12, mat, ends))
        if wires:
            iu, il = inner or (0, .4)
            for k, (a, b) in enumerate(zip(l, u)):
                p, q = L.surf(il, c[k], True), U.surf(iu, c[k], False)
                for d in ((-double, double) if double else (0,)):
                    out.append(wire(p + (d, 0, 0), b + (d, 0, 0), r))   # carries the lift
                if landing:
                    out.append(wire(q, a, r))
            if incidence and shape in ("II",):
                out += [wire(l[0], u[1], r), wire(l[1], u[0], r)]
        self.add(join(out), "struts", both=True)
        return self

    def cabane(self, feet, c=(.12, .66), y=.6, upper="upper", hull="fuselage", mat="ash #9a5d2c", chord=.09, thick=.36, cross=True, extra=()):
        """struts between body and upper wing. feet: [(x, z), ...] on the side of the body, one per chord fraction in c; y: where they meet the wing (number or one per strut); extra: more struts [(from, to), ...]"""
        U, h = self.geo[upper], self.geo[hull]
        y = [y] * len(c) if np.isscalar(y) else y
        P = [(h.at(x, z)[0] - (0, .02, 0), U.surf(q, k, False)) for (x, z), k, q in zip(feet, c, y)]
        out = [strut(a, b, chord, thick, mat) for a, b in P] + [strut(a, b, chord * .8, thick, mat) for a, b in extra]
        self.add(join(out), "struts", both=True)
        if cross:
            f = lambda p: np.asarray(p) * (1, -1, 1)
            self.add(join([wire(P[0][0], f(P[0][1])), wire(f(P[0][0]), P[0][1])]), "struts")
            if len(P) > 1:
                self.add(join([wire(P[0][0], P[1][1]), wire(P[1][0], P[0][1])]), "struts", both=True)
        return self

    def axle_gear(self, feet, axle, d=.70, w=.09, mat="ash #3b2f24", chord=.075, style="spoke", color="#5c4e36", fairing=True, spats=None, cross=True, inset=.13, hull="fuselage"):
        """fixed gear with V struts and a through axle. feet: (x, y[, z]) of the front and rear strut, left side, without z on the underside of the body; axle: (x, y, z) of the wheel"""
        x, y, z = axle
        feet = [f if len(f) > 2 else self.geo[hull].under(*f) + (0, 0, .03) for f in feet]
        e = np.array([x, y - inset, z + .02])
        out = [strut(np.asarray(f, float), e + (.03 if i == 0 else -.03, 0, 0), chord, .4, mat, None) for i, f in enumerate(feet)]
        k = np.linspace(0, 2 * np.pi, 40)
        out.append(tube(np.stack([x + .035 * np.cos(k * 1), y - inset - .035 + .07 * k / k[-1], z + .035 * np.sin(k * 5) * 1.3], 1), .009, 6, "rubber #6b5a42"))   # rubber cord springing
        self.add(join(out), "gear", both=True)
        s = [cyl(.022, 2 * y + w + .06, 14, "steel wear=.4", "y").move(x, -y - w / 2 - .03, z)]
        if fairing:
            s.append(strut((x - .01, -y + inset, z), (x - .01, y - inset, z), .17, .30, mat, None))
        else:
            s += [cyl(.014, 2 * (y - inset), 10, "steel", "y").move(x + q, -y + inset, z) for q in (.05, -.05)]
        if cross:
            a, b = np.asarray(feet[0], float), e
            s += [wire(a, b * (1, -1, 1)), wire(a * (1, -1, 1), b)]
        self.add(join(s), "gear")
        for b, q in (("WheelLeft", 1), ("WheelRight", -1)):
            if b in self.bones:
                self.bone(b, x, q * y, z)
            self.add(wheel(d, w, style, color).move(x, q * y, z), "wheel", b if b in self.bones else None)
        for b, q in (("LandingGearLeft", 1), ("LandingGearRight", -1)):
            if b in self.bones:
                self.bone(b, feet[0][0], q * feet[0][1], feet[0][2])
        if spats:
            self.add(spat(d, w * 1.25, spats, color=color).move(x, y, z), "gear", both=True)
        self.foot = (x, z - d / 2)
        return self

    def skid(self, x, z=None, l=.55, drop=.32, mat="ash #8a6236", key="fuselage"):
        """wooden tail skid with iron shoe and rubber cord, pivot at x under the body"""
        z = self.geo[key].bottom(x) if z is None else z
        a, b = np.array([x + l * .35, 0, z + .04]), np.array([x - l * .65, 0, z - drop])
        t = np.linspace(0, 1, 9)[:, None]
        P = a + (b - a) * t - np.array([0, 0, .05]) * np.sin(t * np.pi)
        s = sweep(P, ring(12, 1, k=3) * (.018, .026), mat, up=(0, 0, 1), scale=1.1 - .35 * t[:, 0])
        shoe = sweep(P[-3:] - (0, 0, .004), ring(12, 1, k=3) * (.020, .020), "steel wear=.6", up=(0, 0, 1))
        m = P[4]
        self.add(join([s, shoe, tube([m + (.02, 0, 0), (m[0] + .03, 0, z + .03)], .016, 8, "rubber #6b5a42"), tube([m + (-.02, 0, 0), (m[0] - .05, 0, z + .03)], .010, 8, "steel")]), "gear")
        return self

    def cables(self, pairs, r=.0022, both=True, horns=True):
        """control cables [(from, to), ...] in metres, with a small horn at the far end"""
        out = []
        for a, b in pairs:
            a, b = np.asarray(a, float), np.asarray(b, float)
            out.append(wire(a, b, r, "steel #6d7174", False, False))
            if horns:
                out.append(box(.05, .006, .05, "steel", .002).move(*(b - (.01, 0, 0))))
        self.add(join(out), "struts", both=both)
        return self

    def tail_wheel(self, x, d=.26, w=.10, z=None, lean=-18, color="#8d979c", key="fuselage", both=False, y=0.0, style="disc"):
        """tail wheel with fork and spring leg under the body; z: height of its axle, else it stands on the ground together with the main wheels of a FighterA"""
        z = z if z is not None else self.foot[1] + (self.foot[0] - x) * .304 + d / 2
        top = np.array([x + math.tan(math.radians(lean)) * (z - self.geo[key].bottom(x)), y, self.geo[key].bottom(x) + .06])
        m = "paint %s wear=.4 dirt=.4 streak=0" % color
        k = np.array([x, y, z + d * .62])
        s = w / 2 + .018
        P = [tube([top, k], [.034, .026], 14, m), cyl(.034, .05, 14, m).move(k[0], y, k[2] - .025), ball(.05, m, 14, (1.3, 1, .7)).move(*top)]
        P += [tube(path([(x, y, z + d * .60), (x, y + q * s * .8, z + d * .56), (x, y + q * s, z + d * .4), (x, y + q * s, z)], 12), .013, 8, m) for q in (1, -1)]
        P.append(cyl(.012, 2 * s + .03, 10, "steel", "y").move(x, y - s - .015, z))
        self.add(join(P), "gear", None, both)
        if "WheelRear" in self.bones and not both:
            self.bone("WheelRear", x, y, z)
        self.add(wheel(d, w, style, color, 28, 3).move(x, y, z), "wheel", "WheelRear" if "WheelRear" in self.bones and not both else None, both)
        return self

    # ---- glass, turrets, engines, jets, stores
    def tint(self, where=None, low=False, **kw):
        """material text for an own part in the colour of a surface; low: the colour of the underside"""
        o = {**self.base, **self.special.get(where, {})}
        c = o["under"] if low and o["under"] else o["top"]
        return ("alu %s rough=.40 tarnish=.2 wear=.15" % c) if o["finish"] == "metal" else "paint %s wear=.35 dirt=.3 streak=0" % c

    def glass(self, key, x0, x1, f0=0.0, f1=1.0, side="both", hoops=(), bars=(), w=.03, color=None, inside="#4f5a49", back=.6, seg=56, n=26, line=True):
        """turns part of a body into framed glass. Whole nose or tail (f0 0, f1 1): from x0 to x1, one of them the end of the body; the body is shortened and gets a lined compartment `back` metres deep.
        Otherwise a field of its skin from f0 to f1 (0 top line, 1 belly) on both sides or one. hoops: x of the frames, bars: places of lengthwise bars (0..1). Put floor, seats and crew inside with add()"""
        g, h = self.geo[key], self.how[key]
        fr = "paint %s wear=.35 dirt=.2 streak=0" % (color or self.base["top"])
        full = f0 <= 0 and f1 >= 1
        t = np.linspace(np.interp(x0, g.X, np.arange(len(g.X))), np.interp(x1, g.X, np.arange(len(g.X))), n)
        xs = np.interp(t, np.arange(len(g.X)), g.X)
        for q in hoops:
            xs[np.argmin(np.abs(xs[1:-1] - q)) + 1] = q
        L = lambda s, e: self.add(s, "glass", h["bone"], h["both"]) if e else None
        lining = "paint %s wear=.3 dirt=.4 streak=0" % inside
        if full:
            F = np.unique(np.round(np.r_[np.linspace(-1, 1, seg + 1), bars, [-b for b in bars]], 5))
            P = g.surf(xs[:, None], F[None] * g.girth(xs)[:, None])
            nose = x1 >= g.x1 - 1e-6
            cols = [int(np.argmin(np.abs(F - q))) for b in bars for q in ({b, -b} if b < 1 else {1})]
            rows = [int(np.argmin(np.abs(xs - q))) for q in hoops] + [0 if nose else len(xs) - 1]
            m = np.array([(x0 + x1) / 2, g.y, float(g.mid((x0 + x1) / 2))])
            self.add(glaze(P, sorted(set(rows)), sorted(set(cols)), w=w, frame=fr, inside=m), "glass", h["bone"], h["both"])
            kw = dict(h["kw"])
            kw["caps"] = (kw["caps"][0], False) if nose else (False, kw["caps"][1])
            kw["x1" if nose else "x0"] = x0 if nose else x1
            h["kw"] = kw
            self.look[key][0] = g.mesh(self.skins[key].sheet, self.name + "." + key, **kw)
            a, b = (x0 - back, x0) if nose else (x1, x1 + back)
            X = np.linspace(a, b, max(4, int(back / .12)))
            B = np.linspace(-1, 1, 41)[None] * g.girth(X)[:, None]
            S = g.surf(X[:, None], B) - g.normal(X[:, None] + 0 * B, B) * .028
            c = S.reshape(-1, 3).mean(0)
            out = [outward(grid(S, mat=lining), c).flip()]
            r = S[0 if nose else -1]
            out.append(outward(Part(r[:-1], [tuple(range(len(r) - 1))], mat=lining, smooth=False), c).flip())
            for i in range(1, len(X), 2):
                e = S[i] - g.normal(X[i] + 0 * B[i], B[i]) * .004
                out.append(sweep(e[:-1], ring(6, 1, k=4) * (.012, .020), lining, closed=True))
            if line:
                self.add(join(out), "cockpit", h["bone"], h["both"])
        else:
            F = np.linspace(f0, f1, max(8, int((f1 - f0) * seg)))
            F = np.unique(np.round(np.r_[F, [b for b in bars if f0 < b < f1]], 5))
            if f0 <= 0:
                F = np.unique(np.r_[-F, F])
            for s in ((1,) if f0 <= 0 or side == "l" else (-1,) if side == "r" else (1, -1)):
                B = s * F[None] * g.girth(xs)[:, None]
                P, N = g.surf(xs[:, None], B), g.normal(xs[:, None] + 0 * B, B)
                m = P.reshape(-1, 3).mean(0) - N.reshape(-1, 3).mean(0)
                cols = [0, len(F) - 1] + [int(np.argmin(np.abs(F - q))) for b in bars for q in ({b, -b} if f0 <= 0 else {b})]
                rows = [0, len(xs) - 1] + [int(np.argmin(np.abs(xs - q))) for q in hoops]
                self.add(glaze(P, sorted(set(rows)), sorted(set(cols)), w=w, frame=fr, inside=m), "glass", h["bone"], h["both"])
                shell = np.concatenate([P + N * .06, (P - N * .10)[:, ::-1]], 1)
                self.cut(key, outward(grid(shell, wrap=True, mat=lining, caps=True, smooth=False), P.reshape(-1, 3).mean(0)))
        return self

    def turret(self, x, z, y=0.0, face=1, kind="dome", key="fuselage", bone=None, pitch=0.0, hole=.92, **kw):
        """gun turret (see turret()) with the middle of its ring at x, z; face 1 looks forward, -1 backwards; hole: radius of the opening cut into the body, as a part of r (0: none).
        bone: gunFront, gunTop or gunBack of the Bomber (chosen by its place when left out); other rigs: the Body"""
        r = kw.get("r", .56)
        if bone is None and self.rig == "Bomber":
            h = self.geo[key]
            bone = "gunFront" if x > h.x1 - .22 * (h.x1 - h.x0) else "gunBack" if x < h.x0 + .2 * (h.x1 - h.x0) else "gunTop"
            bone = None if bone in self.place else bone
        T = np.eye(4)
        T[:3, :3] = rot("y", pitch) @ rot("z", 0 if face > 0 else 180)
        T[:3, 3] = (x, y, z)
        self.add(turret(kind, **{"detail": .22 if self.fine > .8 else .16, **kw}).xf(T), "turret", bone)
        if bone:
            self.bone(bone, x, y, z)
            for i, m in enumerate(muzzles(kind, **{k: v for k, v in kw.items() if k in ("r", "guns", "l", "spread", "tilt", "out", "glass", "hoops", "bars", "gun", "solid")})):
                if "FX_%s_0%d" % (bone, i + 1) in self.bones:
                    self.bone("FX_%s_0%d" % (bone, i + 1), *(T[:3, :3] @ m + T[:3, 3]))
        if hole:
            self.cut(key, cyl(r * hole, 1.3, 40, "paint #23261f rough=.8 wear=.2 streak=0").move(0, 0, -.75).xf(T))
        return self

    def cowling(self, key, x, r, l=1.0, y=0.0, z=0.0, both=False, rows=None, front=.72, nose=.34, back=.95, engine=True, n=9, banks=1, set=.10, lip=.018, gills=16, open=14.0, gill=.16, arc=(0, 360), case="paint #5a6066 wear=.3", inside="paint #6d7058 wear=.3 dirt=.5 streak=0", ring_=True, shut=True, **paint):
        """cowling of a radial engine with the engine in it, round lip and cooling gills: x its front, r greatest radius, l length; front: radius of the mouth and back: radius behind, as parts of r; nose: length of the rounded front as a part of 2 r;
        rows: own cross-sections as for a Hull (oval cowlings such as the P-47: engine and gills follow). n cylinders in `banks` rows, set: metres the engine sits behind the lip; gills: number of flaps, open: degrees, gill: their length,
        arc: degrees round the engine where there are some (0 above, 180 below). Paint it like any body: P.scheme(key, ...), P.panels(key, ...)"""
        if rows is None:
            t = np.linspace(0, np.pi / 2, 8)
            q = [(x - nose * 2 * r * (1 - math.cos(a)), r * (front + (1 - front) * math.sin(a))) for a in t] + [(x - max(l * .7, nose * 2 * r + .05), r), (x - l, r * back)]
            rows = [(a, b, z - b, z + b) for a, b in q]
        if paint:
            self.scheme(key, **paint)
        h = self.hull(key, rows, y=y, both=both, caps=(False, False), nx=34)
        self.mouth(key, lip, min(l * .86, 1.1), inside=inside, taper=1.0 if rows is None else 1.12)
        rf = min(float(h.girth(h.x1)) / math.pi, r) if front else r
        zc = float(h.mid(h.x1 - .3 * l))
        if engine:
            self.add(radial(min(r, float(h.half(h.x1 - .4 * l, zc)[0])) * .90, n, banks, l * .42, case=case, ring_=ring_, seg=12 if self.fine > .8 else 9, nfin=8 if self.fine > .8 else 6).move(h.x1 - set - .06, y, zc), "engine", None, both)
        g = h.girth(h.x0)
        if shut:
            q = h.surf(np.full(48, h.x0 + .02), np.linspace(g, -g, 48, endpoint=False))
            q = q.mean(0) + (q - q.mean(0)) * .97
            self.add(outward(Part(q, [tuple(range(48))], mat=DARK, smooth=False), (9, 0, 0)), key, None, both)
        if gills:
            sheet, out = self.skins[key].sheet, []
            m = self.name + "." + key
            for i in range(gills):
                a0, a1 = (360 * (i + .04) / gills), (360 * (i + .96) / gills)
                c = (a0 + a1) / 2
                if not (arc[0] <= c <= arc[1]):
                    continue
                b = np.linspace(a0, a1, 5) / 180 * g            # over the skin from the top, all the way round
                b = np.where(b > g, b - 2 * g, b)
                E, N = h.surf(np.full(5, h.x0), b), h.normal(np.full(5, h.x0 + .02), b)
                N[:, 0] = 0
                N /= np.linalg.norm(N, axis=1, keepdims=True)
                k = np.linspace(0, 1, 4)[:, None, None]
                S = E[None] + N[None] * (.004 + math.sin(math.radians(open)) * gill * k ** .85) - np.array([1, 0, 0]) * math.cos(math.radians(open)) * gill * k + np.array([.03, 0, 0]) * (1 - k)
                I = S - N[None] * .009
                uv = lambda q: sheet.uv(h.x0 + .012 + .9 * gill * q, np.broadcast_to(b, (4, 5)))
                o = S.reshape(-1, 3).mean(0) - N.mean(0)
                p = outward(grid(S, mat=m, uv=uv(np.repeat(k[:, :, 0], 5, 1))), o) + outward(grid(I, mat=inside), o).flip()
                p = p + grid(np.stack([S[-1], I[-1]]), mat=m, uv=np.stack([uv(np.repeat(k[:, :, 0], 5, 1))[-1]] * 2)) + grid(np.stack([S[:, 0], I[:, 0]]), mat=inside) + grid(np.stack([S[:, -1], I[:, -1]]), mat=inside)
                out.append(p)
            self.add(join(out), key, None, both)
        return h

    def intake(self, key, split=None, cone=None, depth=1.1, lip=.02, inside="alu #8d9193 rough=.5 tarnish=.5", mat=None, taper=.92):
        """jet intake in the front of a body (made with caps=(.., False)): lip, duct and what stands in it. split: 'v' upright or 'h' lying wall (MiG-15/17), width of the wall .09 m or (kind, width, metres behind the lip);
        cone: (radius, metres it stands out, metres behind the lip) of a shock cone (MiG-21)"""
        self.mouth(key, lip, depth, mat, inside, taper=taper)
        g, both = self.geo[key], self.how[key]["both"]
        x, zc = g.x1, float(g.mid(g.x1))
        w, h = float(g.half(x, zc)[0]) - lip * 2, (float(g.top(x)) - float(g.bottom(x))) / 2 - lip * 2
        if split:
            kind, t, back = split if isinstance(split, tuple) else (split, .10, .10)
            X = x - back - np.array([0, .02, .06, .14, .28, depth * .55, depth - back - .01])
            T = t / 2 * np.array([.02, .42, .72, .94, 1, 1, 1.0])
            H = (h if kind == "v" else w) * np.interp(x - X, [0, depth], [1.0, taper])
            P = np.array([[(a, s * c, q * d) for s, q in ((1, -1), (1, 0), (1, 1), (-1, 1), (-1, 0), (-1, -1))] for a, c, d in zip(X, T, H)])
            if kind == "h":
                P = P[..., [0, 2, 1]]
            self.add(outward(grid(P, wrap=True, mat=inside, smooth=True), (X.mean(), 0, 0)).through(("EDGE_SPLIT", dict(split_angle=math.radians(50)))).move(0, g.y, zc), "intake", None, both)
        if cone:
            r, out, back = cone
            k = np.linspace(0, 1, 9)
            pr = [(x - depth * .9, r * .8), (x - back - r * .9, r * 1.0), (x - back - r * .25, r)] + [(x - back + (out + back) * q, r * (1 - q) ** .92) for q in k]
            self.add(spin(pr, 40, "paint #4b5a4d rough=.5 wear=.2 dirt=.2 streak=0").move(0, g.y, zc), "intake", None, both)
        return self

    def nozzle(self, key, l=.14, scale=.93, lip=.012, depth=.9, cone=.55, mat=BURNT, petals=0, taper=.86):
        """jet pipe at the rear of a body (made with caps=(False, ..)): burnt ring that stands out l metres, dark duct and turbine cone (cone: its radius as a part of the pipe, 0 none); petals: number of nozzle flaps"""
        g, both = self.geo[key], self.how[key]["both"]
        x, n = g.x0, 56
        O = g.surf(np.full(n, x), np.linspace(g.girth(x), -g.girth(x), n, endpoint=False))
        c = O.mean(0)
        ro = np.ptp(O[:, 2]) / 2
        at = lambda dx, k: c + (O - c) * k + (dx, 0, 0)
        skin = [at(.03, .985), at(-.01, scale), at(-l * .6, scale * .985), at(-l, scale * .955), at(-l - lip * .5, scale * .955 - lip / ro * .6), at(-l, scale * .955 - lip / ro * 1.2)]
        duct = [skin[-1]] + [at(-l + depth * q, (scale * .955 - lip / ro * 1.2) * (1 + (taper - 1) * q)) for q in (.12, .3, .6, 1)]
        dark = "steel #3a3430 rough=.75 tarnish=.6 wear=.1"
        out = [outward(grid(np.stack(skin), wrap=True, mat=mat), c + (.1, 0, 0)), outward(grid(np.stack(duct), wrap=True, mat=dark), c + (depth / 2, 0, 0)).flip(), outward(Part(duct[-1], [tuple(range(n))], mat=DARK, smooth=False), (9e3, 0, 0))]
        if cone:
            r = ro * scale * cone
            out.append(spin([(-l + depth * .36, .0), (-l + depth * .40, r * .16), (-l + depth * .62, r * .72), (-l + depth * .8, r * .96), (-l + depth, r)], 28, dark).move(c[0], c[1], c[2]))
            for a in range(4):
                out.append(box(depth * .22, ro * scale * .95, .012, dark).move(0, ro * scale * .5, 0).rot("x", 45 + 90 * a).move(c[0] - l + depth * .82, c[1], c[2]))
        for i in range(petals):
            a = 2 * np.pi * i / petals
            out.append(box(l * .9, 2 * np.pi * ro * scale / petals * .86, .008, mat, .003).move(-l * .5, 0, ro * scale + .003).rot("x", math.degrees(a)).move(*c))
        self.add(join(out), "nozzle", self.how[key]["bone"], both)
        self.pipe_end = np.array([x - l, *c[1:]])
        return self

    def fence(self, key, y, c0=0.0, c1=.8, h=.10, t=.012, up=True, under=.0, mat=None, both=True):
        """boundary-layer fence: thin wall h high along the chord from c0 to c1 on a wing; under: how far (chord) it reaches round the leading edge below"""
        w = self.geo[key]
        s = np.linspace(0, 1, 26)
        c = c0 + (c1 - c0) * s ** 1.5
        S = w.surf(np.full(26, float(y)), c, up)
        N = w.normal(np.full(26, float(y)), np.maximum(c, .004), up)
        e = h * np.clip(1 - np.abs(2 * s - 1) ** 7, 0, 1) ** .5 * (1 - .25 * s)
        T = S + N * e[:, None]
        B = S - N * .01
        d = np.array([0, t / 2, 0])
        P = np.stack([B - d, T - d * .9, T + N * t * .25, T + d * .9, B + d], 1)
        self.add(outward(grid(P, wrap=True, mat=mat or self.tint(key), caps=True), S.mean(0)), "fence", both=both)
        return self

    def hang(self, part, y=0.0, c=.35, x=None, gap=.12, key="wing", pylon=True, chord=None, both=True, label="stores", bone=None):
        """hangs a bomb, tank or rocket (centre at the origin) below a wing at y and chord fraction c, or below a body at x (key='fuselage'); gap: metres between them, pylon: with a streamlined carrier"""
        g = self.geo[key]
        if isinstance(g, Hull):
            S = g.under(x, y)
        else:
            le, ch, _, _ = g.plan(y)
            c = float((le - x) / ch) if x is not None else c
            S = g.surf(float(y), c, False)
        lo, hi = part.size()
        q = part.move(S[0], S[1], S[2] - gap - hi[2])
        if pylon and gap > .03:
            L = chord or min(.55 * (hi[0] - lo[0]), .8)
            z0, z1 = S[2] - gap - min(.25 * (hi[2] - lo[2]), .1), S[2] + .05
            q = q + body([(-L * .55, .004, z0, z1, 2.4), (-L * .3, .028, z0, z1, 3), (L * .1, .036, z0, z1, 3), (L * .36, .024, z0, z1, 2.6), (L * .45, .003, z0, z1, 2.2)], 20, self.tint(None, True)).move(S[0], S[1], 0)
        self.add(q, label, bone, both and abs(y) > .01)
        return self

    def floats(self, x, z, y=None, l=6.4, w=.80, h=.66, color=None, struts=(), bars=(.32, .62), cross=True, chord=.10, mat="ash #8a5a30", **kw):
        """floats under a seaplane: bow at x, deck at height z; y: half the distance between a pair, None for one float in the middle. struts: [((x, y, z) on the plane, share of the float's length), ...] for the left side;
        bars: shares of the length where the two are joined"""
        p = pontoon(l, w, h, color=color or self.base["under"], **kw)
        Y = y or 0
        self.add(p.move(x, Y, z), "floats", both=bool(y))
        out = [strut((x - s * l, Y, z - .02), np.asarray(a, float), chord, .38, mat, None) for a, s in struts]
        if len(struts) > 1 and cross:
            q = [((x - s * l, Y, z), np.asarray(a, float)) for a, s in struts]
            out += [wire(q[0][0], q[1][1]), wire(q[1][0], q[0][1])]
        self.add(join(out), "struts", both=True)
        if y:
            mid = [strut((x - s * l, -Y, z - .12 * h), (x - s * l, Y, z - .12 * h), chord * .9, .4, mat, None) for s in bars]
            if cross and len(bars) > 1:
                a, b = (np.array([x - s * l, Y, z - .1 * h]) for s in bars[:2])
                f = np.array([1, -1, 1])
                mid += [wire(a, b * f), wire(a * f, b)]
            self.add(join(mid), "struts")
        self.foot = (x - .5 * l, z - h)
        return self

    def windows(self, xs, z, w=.34, h=.38, key="fuselage", side="both", round=.5, frame=True, mat=None):
        """a row of cabin windows at the places xs and the height z on the side of a body"""
        g = self.geo[key]
        for x in np.atleast_1d(xs):
            f = float(g.arc(float(x), z)[0] / g.girth(float(x)))
            self.patch(key, float(x), f, w, h, mat or WINDOW, .004, round, side, ("paint %s wear=.4 dirt=.3 streak=0" % self.base["top"]) if frame else None, label="glass")
        return self

    def antenna(self, *points, r=.0022):
        """aerial wire over points, with an insulator near its ends"""
        P = [np.asarray(p, float) for p in points]
        out = [tube(np.array([a, b]), r, 5, "steel #3a3c3d") for a, b in zip(P[:-1], P[1:])]
        for a, b in zip(P[:-1], P[1:]):
            d = (b - a) / np.linalg.norm(b - a)
            out.append(tube(np.stack([a + d * .16, a + d * .20, a + d * .24]), [.004, .011, .004], 8, "bone"))
        self.add(join(out), "aerial")
        return self

    def done(self, **show):
        """paints everything and gives the Figure"""
        for s in self.skins.values():
            ready(self._paint(s))
        for k, l in self.tools.items():                         # after the painting: Blender needs the materials for it
            pieces = self.solids.get(k) or [self.look[k][0]]
            for i, p in enumerate(pieces):
                lo, hi = p.size()
                hit = [q for q in l if (q.size()[0] < hi).all() and (q.size()[1] > lo).all()]
                for q in hit:
                    p = p.cut(q)
                pieces[i] = p.through(("EDGE_SPLIT", dict(split_angle=math.radians(38)))) if hit else p
            self.look[k][0] = join(pieces)
        if self.rig in ("Bomber", "JetFighter") and not self.lifted:
            z = [p.size()[0][2] for p, l, b, _ in self.look.values() if len(p.v)] + [p.size()[0][2] for p, l, b in self.parts if l not in ("aerial", "struts") and len(p.v)]
            self.o[2] = .25 - min(z) * self.k
        f = Figure(self.name, self.rig, place={b: tuple(self.u(p)) for b, p in self.place.items()})
        for p, label, bone, both in self.look.values():
            self.add(p, label, bone, both)
        for p, label, bone in self.parts:
            for m in p.mats:
                ready(m)
            f.add(self.u(p), label, bone)
        self.count = {}
        for p, label, _ in self.parts:
            self.count[label] = self.count.get(label, 0) + int((np.diff(p.fs) - 2).sum())
        print("TRIANGLES", "  ".join("%s %d" % (a, b) for a, b in sorted(self.count.items(), key=lambda q: -q[1])))
        f.show = {**dict(ground="air"), **self.show, **show}
        return f


def ready(name):
    """makes an own material before a modifier leaves an empty one of that name behind"""
    import bpy
    if name in mat.DEFINED:
        m = bpy.data.materials.get(name)
        if m and not m.get("kit"):
            m.name = "old." + name
        mat.make(name)


def side_name(m):
    """paint of the left side -> of the right side"""
    return m[:-2] + ".r" if m.endswith(".l") else m[:-2] + ".l" if m.endswith(".r") and not m.startswith("paint") else m


def swap_bone(b):
    if not b:
        return b
    for x, y in (("Left", "Right"), ("_L_", "_R_")):
        if x in b:
            return b.replace(x, y)
        if y in b:
            return b.replace(y, x)
    return b
