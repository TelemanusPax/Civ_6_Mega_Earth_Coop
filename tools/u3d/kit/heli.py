"""Helicopters 1945-1975 (see GUIDE_heli.md). Everything here is in METRES: +X forward, +Y left, +Z up, ground at z = 0.
Trace the outline of a three-view drawing into hull(...), cut windows and doors with regions (rect, poly, disc ...), draw panel lines and markings
on its canvas, add rotors, gear, crew and guns; Heli(...).figure() scales it to the game's size and places the bones."""
import functools
import math
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt
from . import mat
from . import livery as lv
from .core import *
from .core import Part, join, frames, plate as _plate
from .sdf import Sculpt, mesh_of
from .figure import Figure

A = np.asarray
F4 = np.float32


# ---------------------------------------------------------------- smooth lines
def hermite(Q, n):
    """smooth line through points without overshoot, n samples per piece"""
    Q = A(Q, float)
    if len(Q) == 2:
        return Q[0] + (Q[1] - Q[0]) * np.linspace(0, 1, n + 1)[:, None]
    h = np.maximum(np.linalg.norm(np.diff(Q, axis=0), axis=1), 1e-9)[:, None]
    d = np.diff(Q, axis=0) / h
    m = np.zeros_like(Q)
    b = (d[:-1] * h[1:] + d[1:] * h[:-1]) / (h[:-1] + h[1:])
    m[1:-1] = np.where(d[:-1] * d[1:] <= 0, 0, np.sign(d[1:]) * np.minimum(abs(b), 3 * np.minimum(abs(d[:-1]), abs(d[1:]))))
    m[0], m[-1] = 1.5 * d[0] - .5 * m[1], 1.5 * d[-1] - .5 * m[-2]
    t = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    a, c, ma, mc = Q[:-1, None], Q[1:, None], (m[:-1] * h)[:, None], (m[1:] * h)[:, None]
    o = (2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * ma + (3 * t ** 2 - 2 * t ** 3) * c + (t ** 3 - t ** 2) * mc
    return np.concatenate([o.reshape(-1, Q.shape[1]), Q[-1:]])


def curve(pts, n=24):
    """dense smooth line through (x, value) points; (x, value, 0) makes a sharp corner there"""
    P = [tuple(p[:2]) for p in pts]
    c = [0] + [i for i in range(1, len(P) - 1) if len(pts[i]) > 2] + [len(P) - 1]
    o = [hermite(P[a:b + 1], n)[:-1] for a, b in zip(c[:-1], c[1:])]
    return np.concatenate(o + [A(P[-1:], float)])


def around(up, lo, n=24):
    """outline of a side view from two lines given nose to tail; where they share the first or last point that end becomes round -> (upper, lower) dense lines"""
    up, lo = list(up), list(lo)
    nose, tail = tuple(up[0][:2]) == tuple(lo[0][:2]), tuple(up[-1][:2]) == tuple(lo[-1][:2])
    a, b = up[::-1], lo[1:] if nose else lo
    if nose:
        pre, post = (lo[-3:-1], up[-3:-1][::-1]) if tail else ([], [])
        C = curve(pre + a + b + post, n)
        i = (len(pre) + len(a) - 1) * n
        return C[len(pre) * n:i + 1][::-1], C[i:len(C) - len(post) * n if post else None]
    if tail:
        C = curve(up + lo[::-1][1:], n)
        i = (len(up) - 1) * n
        return C[:i + 1], C[i:][::-1]
    return curve(up, n), curve(lo, n)


def look(line, x):
    """value of a dense line at x"""
    o = np.argsort(line[:, 0], kind="stable")
    return np.interp(x, line[o, 0], line[o, 1])


def table(v, x):
    """a number, or a list of (x, value) made smooth"""
    return np.full(len(x), float(v)) if np.isscalar(v) else look(curve(sorted([tuple(p) for p in v], key=lambda p: -p[0])), x)


# ---------------------------------------------------------------- surfaces
def hull(top, bottom, width, widest=None, kt=2.6, kb=2.6, lean=0.0, bow=0.0, res=.025, caps=True, **kw):
    """streamlined body from the lines of a three-view drawing, each a list of points from the nose to the tail.
    top, bottom: (x, z) of the side view; width: (x, half width) of the top view. If top and bottom start (or end) in the same point and the width is 0 there, that end is round.
    widest: height of the widest place; kt, kb: how boxy the upper / lower half is (2 round, 4 rounded box, 7 box); lean: the sides lean in towards the roof (0.1 = 10 %);
    bow: how far the sides lag behind the middle, for curved windscreens. These may be numbers or lists of (x, value). A point (x, value, 0) is a sharp corner; caps: blunt ends are closed. More options: see Skin"""
    T, B = around(top, bottom)
    W = around(width, [(p[0], -p[1]) + tuple(p[2:]) for p in width])[0]
    x1, x0 = max(T[:, 0].max(), B[:, 0].max()), min(T[:, 0].min(), B[:, 0].min())
    u = np.linspace(0, 1, 4000)
    x = np.unique(np.concatenate([x1 - (x1 - x0) * u ** 3, x0 + (x1 - x0) * u ** 3]))[::-1]
    half = lambda x: np.maximum(look(W, np.clip(x - table(bow, x), x0, x1)), 0)
    g = np.abs(np.gradient(np.stack([look(T, x), look(B, x), half(x)], 1), axis=0)).max(1)
    L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), (g[1:] + g[:-1]) / 2))])
    n = max(8, int(L[-1] / res))
    x = np.interp(np.linspace(0, L[-1], n + 1), L, x)
    z1, z0, w = look(T, x), look(B, x), half(x)
    zw = (z1 + z0) / 2 if widest is None else np.clip(table(widest, x), z0 + .02 * (z1 - z0), z1 - .02 * (z1 - z0))
    kt, kb, lean, bow = (table(v, x) for v in (kt, kb, lean, bow))
    m = max(24, int(1.75 * (w.max() * 2 + (z1 - z0).max()) / res / 2))
    p = np.linspace(-np.pi / 2, np.pi / 2, 181)
    c, s, low = np.abs(np.cos(p)), np.abs(np.sin(p)), p < 0
    c[[0, -1]] = 0
    H = np.zeros((n + 1, m + 1, 2))
    for i in range(n + 1):
        y = np.where(low, c ** (2 / kb[i]), c ** (2 / kt[i]) * (1 - lean[i] * s ** (2 / kt[i]))) * w[i]
        z = np.where(low, zw[i] - (zw[i] - z0[i]) * s ** (2 / kb[i]), zw[i] + (z1[i] - zw[i]) * s ** (2 / kt[i]))
        d = np.stack([np.diff(y), np.diff(z)], 1)
        l = np.hypot(*d.T)
        q = np.concatenate([[0], np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))])
        q = np.concatenate([[0], np.cumsum(l / max(l.sum(), 1e-9) + .8 * (q + np.append(q[1:], 0)) / 2 / np.pi)])
        t = np.linspace(0, q[-1], m + 1)
        H[i] = np.stack([np.interp(t, q, y), np.interp(t, q, z)], 1)
    H[1:-1] = (H[:-2] + 2 * H[1:-1] + H[2:]) / 4
    H[:, [0, -1], 0] = 0
    X = x[:, None] - bow[:, None] * (H[..., 0] / np.maximum(w[:, None], 1e-6)) ** 2
    half = np.stack([X, H[..., 0], H[..., 1]], -1)
    P = np.concatenate([half, half[:, -2::-1] * (1, -1, 1)], 1)
    for e, d in ((0, 1), (-1, -1)) if caps else ():
        if w[e] > .02:
            S = P[e]
            c = (S.max(0) + S.min(0)) / 2
            l = np.linalg.norm(S - c, axis=1, keepdims=True)
            r = min(.05, l.min() * .5)
            q = [c + (S - c) * (1 - r * (1 - math.cos(a)) / l) + (d * r * math.sin(a), 0, 0) for a in (.5, 1.05, 1.57)]
            q += [c + (q[-1] - c) * (f, f, f) + (d * r * (1 - f), 0, 0) for f in (.6, .02)]
            P = np.concatenate([P, q]) if e else np.concatenate([q[::-1], P])
    return Skin(P, **kw)


def fin(sections, camber=0.0, res=.03, tip=True, blunt=.03, **kw):
    """wing, fin or stabiliser: sections = [(leading edge point, trailing edge point, thickness), ...] from root to tip. tip: rounded end; blunt: thickness of the trailing edge / thickness"""
    LE, TE, th = [A(s[0], float) for s in sections], [A(s[1], float) for s in sections], [s[2] for s in sections]
    if tip:
        a, b, t = LE[-1], TE[-1], th[-1]
        d = (a - LE[-2]) / np.linalg.norm(a - LE[-2]) + (b - TE[-2]) / np.linalg.norm(b - TE[-2])
        d = d / np.linalg.norm(d) * t * .6
        for q, f in ((.35, .94), (.7, .72), (.92, .4), (1.0, .03)):
            LE.append(a + (b - a) * .10 * (1 - f) + d * q)
            TE.append(b + (a - b) * .10 * (1 - f) + d * q)
            th.append(t * f)
    LE, TE, th = A(LE), A(TE), A(th)
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff((LE + TE) / 2, axis=0), axis=1))])
    s = np.unique(np.concatenate([np.linspace(0, q[-1], max(8, int(q[-1] / res))), q]))
    LE, TE = (np.stack([np.interp(s, q, a[:, i]) for i in range(3)], 1) for a in (LE, TE))
    th = np.interp(s, q, th)
    m = max(14, int(np.linalg.norm(LE - TE, axis=1).max() / res * 1.3))
    c, y = profile(m, blunt)
    C, Y = np.concatenate([c[::-1], c[1:]]), np.concatenate([y[::-1], -y[1:]])
    up = np.cross(TE[0] - LE[0], LE[-1] + TE[-1] - LE[0] - TE[0])
    up = up / np.linalg.norm(up)
    P = LE[:, None] + (TE - LE)[:, None] * C[None, :, None] + up * (Y[None] * th[:, None])[..., None]
    if camber:
        P = P + up * (camber * 4 * C * (1 - C))[None, :, None] * np.linalg.norm(TE - LE, axis=1)[:, None, None]
    P[:, -1] = P[:, 0] = (P[:, 0] + P[:, -1]) / 2
    return Skin(P, **kw)


def profile(n, blunt=.03):
    """symmetrical wing profile: chord positions 0..1 from the leading edge, half thickness (largest value .5)"""
    c = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    y = 5 * (.2969 * np.sqrt(c) - .1260 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1036 * c ** 4)
    return c, y + blunt / 2 * c


def turned(line, a=(0, 0, 0), b=(1, 0, 0), seg=64, n=12, **kw):
    """turned body as a Skin: line = [(distance along the axis, radius), ...], axis from a towards b"""
    pr = curve(line, n)
    f = frame(A(b, float) - A(a, float))
    t = np.linspace(0, 2 * np.pi, seg + 1)
    return Skin(A(a, float) + pr[:, None, :1] * f[:, 0] + pr[:, None, 1:] * (np.cos(t)[:, None] * f[:, 1] + np.sin(t)[:, None] * f[:, 2]), **kw)


# ---------------------------------------------------------------- regions: functions of points and normals, negative inside, in metres
class F:
    """region on a skin: a | b both, a & b common part, a - b without b, a + .01 grown by 1 cm, abs(a) its outline"""

    def __init__(self, fn, r=.05):
        self.fn, self.r = fn, r

    def __call__(self, P, N):
        return self.fn(P, N)

    def __or__(self, o):
        return F(lambda P, N: np.minimum(self(P, N), o(P, N)), self.r)

    def __and__(self, o):
        r = min(self.r, o.r)
        return F(lambda P, N: soft_max(self(P, N), o(P, N), r), r)

    def __neg__(self):
        return F(lambda P, N: -self(P, N), self.r)

    def __sub__(self, o):
        return self & -o

    def __add__(self, d):
        return F(lambda P, N: self(P, N) - d, self.r)

    def __abs__(self):
        return F(lambda P, N: np.abs(self(P, N)), 0)


def soft_max(a, b, r):
    return np.minimum(np.maximum(a, b), -r) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) if r else np.maximum(a, b)


VIEWS = dict(left=((1, 0, 0), (0, 0, 1), (0, 1, 0)), right=((1, 0, 0), (0, 0, 1), (0, -1, 0)), front=((0, 1, 0), (0, 0, 1), (1, 0, 0)), back=((0, 1, 0), (0, 0, 1), (-1, 0, 0)),
             top=((1, 0, 0), (0, 1, 0), (0, 0, 1)), bottom=((1, 0, 0), (0, 1, 0), (0, 0, -1)))


def axes(view):
    """(u axis, v axis, direction towards the viewer) of a view, or your own three vectors"""
    return [A(a, float) for a in (VIEWS[view] if isinstance(view, str) else view)]


def seen(f2, view, r=.05, edge=.08):
    """a 2D distance function fn(u, v) as a region on the side that faces the view: left right front back top bottom, both = left + right; through = seen from the side, but on all sides (roof and nose glass)"""
    if view == "through":
        return F(lambda P, N: f2(P[..., 0], P[..., 2]), r)
    if view == "both":
        return seen(f2, "left", r, edge) | seen(f2, "right", r, edge)
    U, V, D = axes(view)
    return F(lambda P, N: np.maximum(f2(P @ U, P @ V), (edge - N @ D) * .4), r)


def sd_line(pts):
    """distance to a polyline"""
    Q = A(pts, float)

    def fn(u, v):
        best = np.full(np.shape(u), 1e9)
        for q, e in zip(Q[:-1], np.diff(Q, axis=0)):
            a, b = u - q[0], v - q[1]
            t = np.clip((a * e[0] + b * e[1]) / max(e @ e, 1e-12), 0, 1)
            best = np.minimum(best, (a - e[0] * t) ** 2 + (b - e[1] * t) ** 2)
        return np.sqrt(best)
    return fn


def sd_poly(pts):
    """signed distance to a closed outline"""
    Q = A(pts, float)
    ln = sd_line(np.concatenate([Q, Q[:1]]))

    def fn(u, v):
        ins = np.zeros(np.shape(u), bool)
        for q, e in zip(Q, np.roll(Q, -1, 0) - Q):
            if e[1]:
                ins ^= ((v >= q[1]) != (v >= q[1] + e[1])) & (u - q[0] < (v - q[1]) * e[0] / e[1])
        return ln(u, v) * np.where(ins, -1, 1)
    return fn


def inset(pts, r):
    """outline with every edge moved inwards by r"""
    Q = A(pts, float)
    Q = Q if np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]) > 0 else Q[::-1]
    d = np.roll(Q, -1, 0) - Q
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    p = np.roll(n, 1, 0)
    return Q + (n + p) / np.maximum(1 + (n * p).sum(1, keepdims=True), .2) * r


def poly(pts, view="both", r=.05):
    """region: outline in the view's coordinates ((x, z) from the side, (y, z) from the front, (x, y) from the top) with corners rounded by r"""
    f = sd_poly(inset(pts, r) if r else pts)
    return seen(lambda u, v: f(u, v) - r, view, r)


def rect(u0, v0, u1, v1, view="both", r=.05, slant=0.0):
    """rounded rectangle; slant moves its upper edge along u"""
    return poly([(u0, v0), (u1, v0), (u1 + slant, v1), (u0 + slant, v1)], view, r)


def disc(u, v, r, view="both", rv=None):
    k = (rv or r) / r
    return seen(lambda a, b: (np.hypot(a - u, (b - v) / k) - r) * min(1, k), view, 0)


def seg(pts, w=.01, view="both"):
    """stripe of width w along a polyline in the view's coordinates"""
    f = sd_line(pts)
    return seen(lambda u, v: f(u, v) - w / 2, view, 0)


def block(x=None, y=None, z=None, ay=None, r=.05):
    """region between planes: block(x=(1, 2), z=(.9, 9)); ay: limits of |y|"""
    def fn(P, N):
        d = None
        for q, l in ((P[..., 0], x), (P[..., 1], y), (P[..., 2], z), (np.abs(P[..., 1]), ay)):
            if l is not None:
                a = np.maximum(l[0] - q, q - l[1])
                d = a if d is None else soft_max(d, a, r)
        return d
    return F(fn, r)


def plane(p, n):
    """region behind a plane through p with normal n; abs(plane(...)) + .01 is a band 2 cm wide"""
    p, n = A(p, float), A(n, float) / np.linalg.norm(n)
    return F(lambda P, N: (P - p) @ n, 0)


def pipe(a, b, r):
    """region round a line from a to b (hole for an exhaust or a lamp)"""
    a, d = A(a, float), A(b, float) - A(a, float)

    def fn(P, N):
        q = P - a
        return np.linalg.norm(q - np.clip(q @ d / (d @ d), 0, 1)[..., None] * d, axis=-1) - r
    return F(fn, 0)


def wire(lines):
    """region without width: the distance to Lines"""
    A_, D_ = np.concatenate([l.P[:-1] for l in lines]), np.concatenate([np.diff(l.P, axis=0) for l in lines])
    L2 = np.maximum((D_ * D_).sum(1), 1e-12)

    def fn(P, N):
        Q = P.reshape(-1, 3)
        o = np.empty(len(Q))
        for k in range(0, len(Q), 20000):
            q = Q[k:k + 20000]
            best = np.full(len(q), 1e9)
            for a, d, l in zip(A_, D_, L2):
                e = q - a
                w = e - np.clip(e @ d / l, 0, 1)[:, None] * d
                best = np.minimum(best, (w * w).sum(1))
            o[k:k + 20000] = np.sqrt(best)
        return o.reshape(P.shape[:-1])
    return F(fn, 0)


def outside(other, d=0.0):
    """region: the part of a skin that sticks out of another skin by more than d"""
    P = other.P[::2, ::2]
    g = grid(P[:, :-1], wrap=True, flip=other.flip)
    v, f = g.v.tolist(), [f.tolist() for f in g.faces()]
    T = BVHTree.FromPolygons(v, f)
    lo, hi = g.v.min(0) - .3, g.v.max(0) + .3

    def fn(P, N):
        Q = P.reshape(-1, 3)
        o = np.full(len(Q), -.5)
        for i in np.nonzero(((Q > lo) & (Q < hi)).all(1))[0]:
            c, n, _, _ = T.find_nearest(Q[i].tolist())
            e = Q[i] - A(c)
            L = np.linalg.norm(e)
            o[i] = d - (L if e @ A(n) > 0 else -L)
        return o.reshape(P.shape[:-1])
    return F(fn, 0)


# ---------------------------------------------------------------- a skin with openings
class Line:
    """a line on a skin: P points, N normals, st index coordinates. The region it belongs to lies on its left (seen from outside)"""

    def __init__(self, P, N, st, closed):
        self.P, self.N, self.st, self.closed = P, N, st, closed

    def back(self):
        return Line(self.P[::-1], self.N[::-1], self.st[::-1], self.closed)

    def dense(self, step):
        """(points, normals, st) every step metres"""
        c = (lambda a: np.concatenate([a, a[:1]])) if self.closed else (lambda a: a)
        P, st = c(self.P), c(self.st).copy()
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))[:-1 if self.closed else None]
        f = lambda a: np.stack([np.interp(t, s, a[:, k]) for k in range(a.shape[1])], 1)
        return f(P), f(c(self.N)), f(st)


def thin(P, tol, far):
    """numbers of the points to keep (Douglas-Peucker, no gap longer than far)"""
    keep, st = {0, len(P) - 1}, [(0, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2:
            continue
        d, q = P[b] - P[a], P[a + 1:b] - P[a]
        L = np.linalg.norm(d)
        e = np.linalg.norm(q - np.outer(q @ d / max(L * L, 1e-12), d), axis=1) if L > 1e-9 else np.linalg.norm(q, axis=1)
        k = int(e.argmax())
        if e[k] < tol:
            if L < far:
                continue
            k = (b - a) // 2 - 1
        keep.add(a + 1 + k)
        st += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


COATS = set()                                                   # materials whose uv runs from 0 to 1


class Skin:
    """a surface given as a dense table of points P (along, around + 1). Cut windows and doors with regions, draw on its canvas, then parts()"""

    def __init__(self, P, name="hull", step=.10, inner=None, thick=.03, ppm=240, paint=None):
        """step: size of the facets; inner: material of the inside (None = closed body); thick: distance of the inside; ppm: pixels per metre of the canvas; paint: a material text instead of a canvas"""
        self.P, self.name, self.step, self.inner, self.thick, self.ppm, self.paint = A(P, float), name, step, inner, thick, ppm, paint
        self.S, self.T = self.P.shape[0] - 1, self.P.shape[1] - 1
        self.cuts, self.more, self._c = [], [], None
        self.normals()

    def normals(self):
        ps = np.gradient(self.P, axis=0)
        q = self.P[:, :-1]
        pt = (np.roll(q, -1, 1) - np.roll(q, 1, 1)) / 2
        pt = np.concatenate([pt, pt[:, :1]], 1)
        n = np.cross(ps, pt)
        n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
        for i, k in ((0, 1), (-1, -2)):                         # ends that close to a point
            if np.ptp(self.P[i], axis=0).max() < 1e-4:
                m = n[k].mean(0)
                n[i] = m / max(np.linalg.norm(m), 1e-9)
        c = q.mean(1, keepdims=True)
        self.flip = np.sum((self.P - c) * n) < 0
        self.N = -n if self.flip else n
        self.ds, self.dt = np.linalg.norm(ps, axis=2).mean(), np.linalg.norm(pt, axis=2).max(1).max()

    def ev(self, st, what="P"):
        """points (or normals; what="PN": both) at index coordinates"""
        st = A(st, float)
        s, t = np.clip(st[..., 0], 0, self.S), st[..., 1]
        i, j = np.minimum(s.astype(int), self.S - 1), np.floor(t).astype(int)
        u, v = (s - i)[..., None], (t - j)[..., None]
        j = np.where(t == self.T, self.T - 1, j % self.T)
        v = np.where((t == self.T)[..., None], 1.0, v)
        k = i * (self.T + 1) + j
        w = ((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v)
        out = []
        for q in what:
            a = getattr(self, q).reshape(-1, 3)
            r = a[k] * w[0] + a[k + 1] * w[1] + a[k + self.T + 1] * w[2] + a[k + self.T + 2] * w[3]
            out.append(r / np.maximum(np.sqrt((r * r).sum(-1, keepdims=True)), 1e-9) if q == "N" else r)
        return out[0] if len(what) == 1 else out

    def at(self, u, v, view="left"):
        """(point, normal) of the skin where the view sees (u, v)"""
        U, V, D = axes(view)
        q, m = self.P[:, :-1].reshape(-1, 3), self.N[:, :-1].reshape(-1, 3)
        k = int(np.where(m @ D > .02, (q @ U - u) ** 2 + (q @ V - v) ** 2, 1e9).argmin())
        n, e = m[k], U * (u - q[k] @ U) + V * (v - q[k] @ V)
        e = e - D * (e @ n) / max(n @ D, .1)                    # slide along the tangent plane
        return q[k] + (e if np.linalg.norm(e) < 3 * max(self.ds, self.dt) else 0), n

    def touch(self, *p, sink=.01):
        """the point of the skin nearest to p, `sink` metres inside: where a strut, step or rack begins"""
        p = A(p[0] if len(p) == 1 else p, float)
        d = ((self.P - p) ** 2).sum(2)
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        n = self.N[i, j]
        q = p - n * ((p - self.P[i, j]) @ n)
        return (q if np.linalg.norm(q - self.P[i, j]) < 2 * max(self.ds, self.dt) else self.P[i, j]) - n * sink

    def on(self, part, u, v, view="left", turn=0.0, up=(0, 0, 1), lift=0.0):
        """puts a part modelled on the xy plane (z outwards, x forward) on the skin where the view sees (u, v)"""
        p, n = self.at(u, v, view)
        f = frame(n, up if abs(n @ A(up, float)) < .95 else (1, 0, 0))      # x = outwards, y side, z up
        s = f[:, 1] if f[0, 1] > 0 or abs(f[0, 1]) < .05 else -f[:, 1]
        m = np.eye(4)
        m[:3, :3] = np.stack([s, np.cross(n, s), n], 1) @ rot("z", turn)
        m[:3, 3] = p + n * lift
        return place(part, m)

    def lines(self, f, level=0.0, tol=.0015, far=.16, G=None):
        """the outline of a region on this skin -> list of Line"""
        G = (f(self.P, self.N) if G is None else G) - level
        neg, T = G < 0, self.T
        pt, nb = {}, {}

        def cross(i, j, k, l, key):
            if key not in pt:
                w = G[i, j] / (G[i, j] - G[k, l])
                pt[key] = (i + (k - i) * w, j + (l - j) * w)
            return key
        c = neg[:-1, :-1].astype(int) + neg[1:, :-1] + neg[:-1, 1:] + neg[1:, 1:]
        for i, j in zip(*(x.tolist() for x in np.nonzero((c > 0) & (c < 4)))):
            e = []
            if neg[i, j] != neg[i, j + 1]:
                e.append(cross(i, j, i, j + 1, (0, i, j)))
            if neg[i, j + 1] != neg[i + 1, j + 1]:
                e.append(cross(i, j + 1, i + 1, j + 1, (1, i, (j + 1) % T)))
            if neg[i + 1, j + 1] != neg[i + 1, j]:
                e.append(cross(i + 1, j, i + 1, j + 1, (0, i + 1, j)))
            if neg[i + 1, j] != neg[i, j]:
                e.append(cross(i, j, i + 1, j, (1, i, j)))
            if len(e) == 4 and neg[i, j] != (G[i:i + 2, j:j + 2].mean() < 0):
                e = e[1:] + e[:1]
            for a, b in zip(e[::2], e[1::2]):
                nb.setdefault(a, []).append(b)
                nb.setdefault(b, []).append(a)
        out, done = [], set()
        for start in sorted(nb, key=lambda k: len(nb[k])):      # open lines first
            if start in done:
                continue
            ch, prev, cur, closed = [start], None, start, False
            done.add(start)
            while True:
                n = [k for k in nb[cur] if k != prev and (k not in done or (k == start and len(ch) > 2))]
                if not n:
                    break
                prev, cur = cur, n[0]
                if cur == start:
                    closed = True
                    break
                ch.append(cur)
                done.add(cur)
            if len(ch) < 3:
                continue
            st = A([pt[k] for k in ch])
            st[:, 1] = np.unwrap(st[:, 1], period=T)
            Q = self.ev(st)
            k = thin(np.concatenate([Q, Q[:1]]), tol, far)[:-1] if closed else thin(Q, tol, far)
            k = [k[0]] + [b for a, b in zip(k[:-1], k[1:]) if np.linalg.norm(Q[a] - Q[b]) > .004]
            if closed and len(k) > 3 and np.linalg.norm(Q[k[-1]] - Q[k[0]]) < .004:
                k = k[:-1]
            if len(k) < (4 if closed else 2):
                continue
            st = st[k]
            P, N = self.ev(st), self.ev(st, "N")
            _, S, _ = frames(P, N, closed)
            e = min(.01, abs(level) / 2) if level else .01
            l = Line(P, N, st, closed)
            out.append(l if np.sum(f(P + S * e, N) - f(P - S * e, N)) < 0 else l.back())
        return out

    def trace(self, pts, view="both", step=.06):
        """an open line drawn in a view as points (u, v) -> list of Line on the skin (seams, rows of rivets, rails)"""
        if view == "both":
            return self.trace(pts, "left", step) + self.trace(pts, "right", step)
        U, V, D = axes(view)
        Q = A(pts, float)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
        t = np.unique(np.concatenate([s, np.linspace(0, s[-1], max(2, int(s[-1] / step)))]))
        Q = np.stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], 1)
        P, N = self.P[:, :-1].reshape(-1, 3), self.N[:, :-1].reshape(-1, 3)
        m = np.nonzero(N @ D > .03)[0]
        a, b = P[m] @ U, P[m] @ V
        k = m[[int(((a - u) ** 2 + (b - v) ** 2).argmin()) for u, v in Q]]
        st = np.stack(np.divmod(k, self.T), 1).astype(float)
        for _ in range(4):                                      # to the exact place
            p = self.ev(st)
            i, j = np.clip(st[:, 0].astype(int), 0, self.S - 1), st[:, 1].astype(int) % self.T
            ds, dt = self.P[i + 1, j] - self.P[i, j], self.P[i, j + 1] - self.P[i, j]
            a, b, c, d = ds @ U, dt @ U, ds @ V, dt @ V
            e, f = Q[:, 0] - p @ U, Q[:, 1] - p @ V
            q = a * d - b * c
            q = np.where(np.abs(q) < 1e-9, 1e9, q)
            st = st + np.clip(np.stack([(d * e - b * f) / q, (a * f - c * e) / q], 1), -2, 2)
            st[:, 0] = np.clip(st[:, 0], 0, self.S - 1e-6)
        st[:, 1] = np.unwrap(st[:, 1], period=self.T)
        return [Line(self.ev(st), self.ev(st, "N"), st, False)]

    def section(self, p, n, d=0.0):
        """the outline of the skin in a plane (d metres inside the skin)"""
        l = max(self.lines(plane(p, n)), key=lambda l: len(l.P))
        return l.P - l.N * d

    def floor(self, z, x=None, d=.04, thick=.03, mat="alu", y=None, holes=()):
        """level plate that fits into the hull at height z, between x = (from, to)"""
        q = self.section((0, 0, z), (0, 0, 1), d)[:, :2]
        q[:, 0] = np.clip(q[:, 0], *(x or (-1e9, 1e9)))
        q[:, 1] = np.clip(q[:, 1], *(y or (-1e9, 1e9)))
        return plate(tidy(q), thick, mat, holes, plane="xy").move(0, 0, z)

    def wall(self, x, z=None, d=.035, thick=.025, mat="paint", y=None, holes=()):
        """cross wall that fits into the hull at x, between z = (from, to); holes: outlines of (y, z)"""
        q = self.section((x, 0, 0), (1, 0, 0), d)[:, 1:]
        q[:, 1] = np.clip(q[:, 1], *(z or (-1e9, 1e9)))
        q[:, 0] = np.clip(q[:, 0], *(y or (-1e9, 1e9)))
        return plate(tidy(q), thick, mat, holes, plane="yz").move(x)

    # ---- openings
    def window(self, f, frame=.022, high=.006, deep=.012, glass="pane", rim="rubber #171716"):
        """panes in the region f with a raised frame; bars between panes: use f - seg(...)"""
        self.cuts.append(dict(f=f, kind="window", frame=frame, high=high, deep=deep, glass=glass, rim=rim))
        return self

    def hole(self, f, frame=0.0, high=.005, rim=None, deep=None):
        self.cuts.append(dict(f=f, kind="hole", frame=frame, high=high, rim=rim, deep=deep))
        return self

    def door(self, f, windows=None, move=None, gap=.007, off=False, proud=0.0, inner=None, frame=.022, rim="rubber #171716", glass="pane", extra=(), seal=0.0, opening=None):
        """a door or hatch cut out of the skin. windows: region of its panes; move: 4x4 matrix of the open door (slide, swing); off: taken off;
        extra: parts that move along (handles, inner frames); seal: width of a rubber seal round the opening; opening: region of the hole when it is larger than the door"""
        self.cuts.append(dict(f=opening or f, leaf_f=f, kind="door", gap=gap, windows=windows, move=move, off=off, proud=proud, inner=inner, frame=frame, rim=rim, glass=glass, extra=[extra] if isinstance(extra, Part) else list(extra),
                              high=.006, deep=.012, seal=seal))
        return self

    def free(self, l):
        """the pieces of a line that do not cross openings"""
        P, N, st = l.dense(.04)
        ok = np.ones(len(P), bool)
        for c in self.cuts:
            ok &= c["f"](P, N) > .005
        if ok.all():
            return [l]
        out = []
        for k in np.split(np.arange(len(P)), np.nonzero(np.diff(ok.astype(int)))[0] + 1):
            if ok[k[0]] and len(k) > 1:
                k = k[thin(P[k], .002, .2)]
                out.append(Line(P[k], N[k], st[k], False))
        return out

    def strip(self, f, w=.03, h=.006, mat=None, level=0.0, side=0.0):
        """raised band along the outline of a region or along trace(...) (rails, doublers, frames). Interrupted at openings that are already cut"""
        for l in self.lines(f, level) if isinstance(f, F) else f:
            self.more += [(ribbon(k, w, h, side), mat, "fittings") for k in self.free(l)]
        return self

    def ribs(self, xs, w=.03, h=.04, mat=None):
        """frames on the inside at the given x (or regions whose outline they follow)"""
        for x in xs:
            for l in self.lines(plane((x, 0, 0), (1, 0, 0)) if np.isscalar(x) else x, far=.12):
                for k in self.free(l):
                    k = Line(k.P - k.N * self.thick, -k.N, k.st, k.closed)
                    self.more.append((ribbon(k, w, h, low=self.thick * .3), mat or self.inner, "inside"))
        return self

    @property
    def canvas(self):
        if self._c is None:
            self._c = Canvas(self)
        return self._c

    # ---- mesh
    def facets(self, step, lines):
        """triangles over the whole skin that follow all lines: index coordinates of the points, triangles"""
        nt = max(1, int(round(self.T * self.dt / step / 8))) * 8
        a = np.percentile(np.degrees(np.arccos(np.clip((self.N[1:] * self.N[:-1]).sum(2), -1, 1))), 90, axis=1)          # degrees of bend per row
        q = np.concatenate([[0], np.cumsum(np.maximum(np.linalg.norm(np.diff(self.P, axis=0), axis=2).max(1) / (step * 2.6), np.convolve(np.pad(a, 2, "edge"), np.ones(5) / 5, "valid") / (80 * step)))])
        s = np.interp(np.linspace(0, q[-1], max(4, int(round(q[-1]))) + 1), q, np.arange(self.S + 1))
        e = np.nonzero(np.maximum(np.append(a, 0), np.append(0, a)) > 14)[0]                      # rows at edges must stay
        s = np.unique(np.concatenate([s[np.abs(s[:, None] - e[None]).min(1) > .5] if len(e) else s, e, [0, self.S]]))
        g = np.stack(np.meshgrid(s, np.linspace(0, self.T, nt + 1), indexing="ij"), -1)
        G3 = self.ev(g)
        w = np.linalg.norm(np.diff(G3, axis=1), axis=2).sum(1) / nt                                # slender places need fewer columns
        w = 2 ** np.clip(np.floor(np.log2(step * 1.05 / np.maximum(w, 1e-6))), 0, 3).astype(int)
        keep = np.arange(nt + 1)[None] % np.minimum(w, max(1, nt // 8))[:, None] == 0
        pts, edges = [], []
        for l in lines:
            Q = (np.concatenate([l.st, l.st[:1]]) if l.closed else l.st).copy()
            Q[:, 1] = np.unwrap(Q[:, 1], period=self.T)
            D = l.dense(step * .35)[0]
            for c in np.array_split(D, max(1, len(D) // 100)):  # grid points near the line give way
                w = np.nonzero(((G3 > c.min(0) - step) & (G3 < c.max(0) + step)).all(2) & keep)
                if len(w[0]):
                    d = np.linalg.norm(G3[w][:, None] - c[None], axis=2).min(1) < step * .36
                    keep[w[0][d], w[1][d]] = False
            for a, b in zip(Q[:-1], Q[1:]):                     # cut where the line passes the seam
                k = math.floor(min(a[1], b[1]) / self.T + 1e-9)
                y, n = (k + 1) * self.T, len(pts)
                if max(a[1], b[1]) > y + 1e-7 and abs(b[1] - a[1]) > 1e-9:
                    s, up = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]), b[1] > a[1]
                    pts += [(a[0], a[1] - (k if up else k + 1) * self.T), (s, self.T if up else 0), (s, 0 if up else self.T), (b[0], b[1] - (k + 1 if up else k) * self.T)]
                    edges += [(n, n + 1), (n + 2, n + 3)]
                else:
                    pts += [(a[0], a[1] - k * self.T), (b[0], b[1] - k * self.T)]
                    edges.append((n, n + 1))
        keep[[0, -1]] = True
        keep[:, 0] = keep[:, -1] = keep[:, 0] & keep[:, -1]
        al = np.concatenate([A(pts, float).reshape(-1, 2), g[keep]])
        u, inv = np.unique(np.round(al, 5), axis=0, return_inverse=True)
        inv = inv.ravel().tolist()
        sc = A((self.ds, self.dt))
        ed = {(min(inv[a], inv[b]), max(inv[a], inv[b])) for a, b in edges if inv[a] != inv[b]}
        r = delaunay_2d_cdt([Vector(p) for p in (u * sc).tolist()], sorted(ed), [], 0, 1e-7, False)
        return A([tuple(p) for p in r[0]], float).reshape(-1, 2) / sc, A(r[2], int).reshape(-1, 3)

    def pick(self, st, tri, mask, out=0.0, mat=None, back=False):
        """a Part from the triangles of a mask, moved out along the normals"""
        t = tri[mask]
        if not len(t):
            return None
        P, N = self.ev(st), self.ev(st, "N")
        _, first, inv = np.unique(np.round(P, 5), axis=0, return_index=True, return_inverse=True)
        q = inv.ravel()[t]
        ok = (q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 0] != q[:, 2])
        t, q = t[ok], q[ok]
        used, q2 = np.unique(q, return_inverse=True)
        k, q2 = first[used], q2.reshape(-1, 3)
        V = P[k] + N[k] * out
        a = V[q2]
        s = np.sum(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * N[k][q2[:, 0]], 1) < 0
        s = s != back                                           # every triangle looks outwards (or inwards)
        q2, t = np.where(s[:, None], q2[:, ::-1], q2), np.where(s[:, None], t[:, ::-1], t)
        return Part(V, q2, uv=(st[t] / (self.S, self.T)).reshape(-1, 2), mat=mat or "paint", at=dict(nrm=-N[k] if back else N[k]))

    def parts(self):
        """list of (part, label)"""
        cuts, lines = self.cuts, []
        inner = self.inner
        for c in cuts:
            c["line"] = self.lines(c["f"])
            lines += c["line"]
            c["leaf"], c["panes"] = c["line"], []
            if c["kind"] == "door" and not c["off"]:
                if c["gap"] or c["leaf_f"] is not c["f"]:
                    c["leaf"] = self.lines(c["leaf_f"], -c["gap"])
                    lines += c["leaf"]
                if c["windows"] is not None:
                    c["panes"] = self.lines(c["windows"])
                    lines += c["panes"]
        skin = self.paint or (self._c.material() if self._c is not None else "paint")
        out = []
        for inside in ((False, True) if inner else (False,)):
            st, tri = self.facets(self.step * (1.7 if inside else 1), lines)
            c3, n3 = self.ev(st[tri]).mean(1), self.ev(st[tri].mean(1), "N")
            body = np.ones(len(tri), bool)
            for c in cuts:
                d = c["f"](c3, n3)
                body &= d >= 0
                if c["kind"] == "window" and not inside:
                    c["part"] = self.pick(st, tri, d < 0, -c["deep"], c["glass"])
                if c["kind"] == "door" and not c["off"]:
                    leaf, w = c["leaf_f"](c3, n3) < -c["gap"], c["windows"](c3, n3) < 0 if c["windows"] is not None else np.zeros(len(d), bool)
                    if not inside:
                        c["skin"], c["pane"] = self.pick(st, tri, leaf & ~w, c["proud"], skin), self.pick(st, tri, leaf & w, c["proud"] - c["deep"], c["glass"])
                    else:
                        c["back"] = self.pick(st, tri, leaf & ~w, c["proud"] - self.thick, c["inner"] or inner, back=True)
            out.append((self.pick(st, tri, body, -self.thick if inside else 0, inner if inside else skin, back=inside), "inside" if inside else "hull"))
        t = self.thick if inner else .025
        for c in cuts:
            for l in c["line"]:
                out.append((rim(l, 0, -(c.get("deep") or t), inner or skin), "hull"))
                if c["kind"] != "door" and c["frame"]:
                    out.append((gasket(l, c["frame"], c["high"], (c.get("deep") or .01) + .004, c["rim"] or skin), "fittings"))
                if c.get("seal"):
                    out.append((gasket(l, c["seal"], .006, .02, c["rim"]), "fittings"))
            if c["kind"] == "window":
                out.append((c["part"], "glass"))
            if c["kind"] == "door" and not c["off"]:
                a, m = c["proud"], self._c.plain if self._c else self.paint or skin
                g = [(c["skin"], "hull"), (c.get("back"), "inside"), (c["pane"], "glass")]
                g += [(rim(l, a, a - t, m, out=True), "hull") for l in c["leaf"]]
                for l in c["panes"]:
                    g.append((rim(l, a, a - t, m), "hull"))
                    if c["frame"]:
                        g.append((gasket(l, c["frame"], c["high"], c["deep"] + .004, c["rim"], a), "fittings"))
                g += [(p, "fittings") for p in c["extra"]]
                out += [(place(p, c["move"]) if c["move"] is not None else p, l) for p, l in g if p is not None]
        out += [(p.mat(m or (skin if skin not in COATS else self._c.plain)), l) for p, m, l in self.more]
        return [(p, l) for p, l in out if p is not None]


def tidy(q, d=.004):
    """outline without doubled points and without points on straight lines"""
    q = A(q, float)
    q = q[np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > d]
    a, b = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
    return q[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-6 * 5]


def place(p, m):
    """moves a part by a 4x4 matrix together with its stored normals"""
    m = A(m, float)
    q = p.xf(m)
    if "nrm" in q.at:
        q.at["nrm"] = q.at["nrm"] @ np.linalg.inv(m[:3, :3])
    return q


def right(p):
    """closed part with its faces outwards"""
    t, _ = p.tris()
    a = p.v[p.lv[t]]
    return p if np.sum(np.cross(a[:, 0], a[:, 1]) * a[:, 2]) >= 0 else p.flip()


def rim(l, a, b, mat, out=False):
    """the edge of an opening: a strip from height a down to b, looking into the opening (out: the edge of a leaf, looking away from it)"""
    P = [l.P + l.N * a, l.P + l.N * b]
    return grid(np.stack(P[::-1] if out else P), wrap=l.closed, mat=mat)


def ribbon(l, w, h, side=0.0, mat="paint", low=None):
    """raised band along a Line, h high; low: how deep it reaches under the line"""
    b, low = min(h * .5, w * .2), h if low is None else low
    o = [(-w / 2, -low), (w / 2, -low), (w / 2 - b * .3, h), (-w / 2 + b * .3, h)]
    return right(sweep(l.P, A(o) + (side, 0), mat, up=l.N, closed=l.closed))


def gasket(l, w, h, deep, mat, out=0.0):
    """window frame: sits on the edge of an opening, w wide on the skin, reaching down to the glass"""
    o = [(.006, -deep), (.005, h * .7), (-w * .3, h), (-w, h * .3), (-w, -.004)]
    return right(sweep(l.P + l.N * out, o[::-1], mat, up=l.N, closed=l.closed))


def slide(dx, out=.05, yaw=0.0, pivot=(0, 0, 0), dz=0.0):
    """matrix of a sliding door: moved along x, out from the hull (+y for the left side), turned by yaw degrees about the pivot"""
    m = np.eye(4)
    m[:3, :3] = rot("z", yaw)
    m[:3, 3] = A(pivot, float) - m[:3, :3] @ A(pivot, float) + (dx, out, dz)
    return m


def swing(a, b, deg):
    """matrix of a hinged door: turned by deg about the hinge line from a to b"""
    m = np.eye(4)
    m[:3, :3] = rot(A(b, float) - A(a, float), deg)
    m[:3, 3] = A(a, float) - m[:3, :3] @ A(a, float)
    return m


# ---------------------------------------------------------------- the canvas of a skin
_T = np.random.default_rng(5).random((64, 64, 64)).astype(F4)


def noise(P, size=1.0, seed=0, oct=3):
    """smooth random field 0..1 at points; size: metres per spot, a number or (x, y, z)"""
    out, tot, a = 0, 0, 1.0
    for k in range(oct):
        q = P / A(size, float) * 2.03 ** k + seed * 7.31 + k * 3.7
        i = np.floor(q).astype(int)
        f = (q - i).astype(F4)
        f = f * f * (3 - 2 * f)
        i &= 63
        j = (i + 1) & 63
        x, y, z = f[..., 0], f[..., 1], f[..., 2]
        g = lambda a_, b_: _T[a_, b_, i[..., 2]] * (1 - z) + _T[a_, b_, j[..., 2]] * z
        v = (g(i[..., 0], i[..., 1]) * (1 - y) + g(i[..., 0], j[..., 1]) * y) * (1 - x) + (g(j[..., 0], i[..., 1]) * (1 - y) + g(j[..., 0], j[..., 1]) * y) * x
        out, tot, a = out + a * v, tot + a, a * .5
    return out / tot


def step01(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Canvas:
    """the paint of a skin: colour, roughness, bare metal, relief. All places are given as regions in metres (see F)"""
    B = 16

    def __init__(self, skin):
        self.skin, P, B = skin, skin.P, self.B
        ls, lt = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).max(), np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1).max()
        self.w, self.h = (min(512, max(4, math.ceil(l * skin.ppm / B))) * B for l in (ls, lt))
        self.px = ls / self.w
        sh = (self.h, self.w)
        self.col, self.rough, self.metal, self.hi, self.wash = np.full(sh + (3,), .4, F4), np.full(sh, .55, F4), np.zeros(sh, F4), np.zeros(sh, F4), np.zeros(sh, F4)
        c = np.stack(np.meshgrid((np.arange(self.w // B) + .5) * B / self.w * skin.S, (np.arange(self.h // B) + .5) * B / self.h * skin.T), -1)
        self.bP, self.bN = skin.ev(c), skin.ev(c, "N")
        e = A((B / 2 / self.w * skin.S, B / 2 / self.h * skin.T))
        self.br = np.max([np.linalg.norm(skin.ev(c + e * s) - self.bP, axis=2) for s in ((1, 1), (1, -1), (-1, 1), (-1, -1))], 0)
        g = np.linalg.norm(np.diff(P, axis=1), axis=2)
        g = np.concatenate([np.zeros((len(g), 1)), np.cumsum(g, 1)], 1)
        self.girth = g - g[:, skin.T // 2:skin.T // 2 + 1]      # metres over the skin from the top centre line
        self.girth *= 1 if P[skin.S // 2, skin.T // 4 * 3, 1] > 0 else -1
        self.opt, self.plain, self.done = dict(), "paint #5a5f4a", None

    def near(self, f, m=0.0, both=False):
        """pixels in a region grown by m (both: on its outline): lists of (rows, columns, points, normals, distances)"""
        d = f(self.bP, self.bN)
        bj, bi = np.nonzero((np.abs(d) if both else d) < m + self.br * 1.5 + .01)
        B, a = self.B, np.arange(self.B)
        for k in range(0, len(bj), 4000):
            r = np.broadcast_to(bj[k:k + 4000, None, None] * B + a[None, :, None], (len(bj[k:k + 4000]), B, B)).ravel()
            c = np.broadcast_to(bi[k:k + 4000, None, None] * B + a[None, None, :], (len(bj[k:k + 4000]), B, B)).ravel()
            st = np.stack([(c + .5) / self.w * self.skin.S, (r + .5) / self.h * self.skin.T], -1)
            P, N = self.skin.ev(st, "PN")
            d = f(P, N)
            q = (np.abs(d) if both else d) < m + self.px
            yield r[q], c[q], P[q], N[q], d[q]

    def lay(self, r, c, k, color=None, rough=None, metal=None):
        """paints pixels with cover k"""
        k = np.clip(k, 0, 1).astype(F4)
        if color is not None:
            q = lv.rgb(color) if isinstance(color, str) else color
            self.col[r, c] += (q - self.col[r, c]) * k[:, None]
            if metal is None:
                self.metal[r, c] *= 1 - k
        if rough is not None:
            self.rough[r, c] += (rough - self.rough[r, c]) * k
        if metal is not None:
            self.metal[r, c] += (metal - self.metal[r, c]) * k

    def base(self, color, rough=.55, **opt):
        """the main colour. Options of the material: fade (sun-bleached), dirt, streak, chips, wobble (buckled sheet), coat (clear gloss)"""
        self.col[:], self.rough[:] = lv.rgb(color), rough
        self.opt.update(opt)
        self.plain = "paint %s rough=%.2f wear=%.2f" % (color, rough, opt.get("chips", .3))
        return self

    def area(self, f, color, soft=.0, rough=None, metal=None, cover=1.0, worn=0.0):
        """fills a region with a colour; soft: width of a sprayed edge; worn: rubbed off in places"""
        s = max(soft, self.px)
        for r, c, P, N, d in self.near(f, s):
            k = np.clip(.5 - d / s, 0, 1) * cover
            if worn:
                k *= 1 - step01(noise(P, .08, 3, 4), .72 - worn * .3, .78 - worn * .3)
            self.lay(r, c, k, color, rough, metal)
        return self

    def camo(self, items, soft=.03, where=None):
        """camouflage: [(colour, pattern), ...]; pattern: a region, or a pattern of livery.py (bands, blotches, areas) laid over the skin: p = x, q = metres to the left of the top line"""
        for color, f in items:
            if not isinstance(f, F):
                f = F(lambda P, N, fl=f: -fl(P[..., 0], self.over(P)), 0)
            self.area(f if where is None else f & where, color, soft)
        return self

    def over(self, P):
        """metres over the skin from the top centre line (approximately, from the height and side)"""
        s = self.skin
        i = np.clip(np.searchsorted(-s.P[:, s.T // 2, 0], -P[..., 0]), 0, s.S)
        T = s.T // 2
        z = s.P[:, T:, 2] if s.P[s.S // 2, T + T // 2, 1] > 0 else s.P[:, T::-1, 2]
        g = np.abs(self.girth[:, T:] if s.P[s.S // 2, T + T // 2, 1] > 0 else self.girth[:, T::-1])
        out = np.zeros(P.shape[:-1])
        fi, fP, fo = i.ravel(), P.reshape(-1, 3), out.ravel()
        for r in np.unique(fi):                                 # one cross-section after the other
            m = fi == r
            half = s.P[r, T:, 1:] if s.P[s.S // 2, T + T // 2, 1] > 0 else s.P[r, T::-1, 1:]
            k = max(1, len(half) // 40)
            h, l = half[::k], g[r][::k]
            d = (np.abs(fP[m, 1])[:, None] - np.abs(h[None, :, 0])) ** 2 + (fP[m, 2][:, None] - h[None, :, 1]) ** 2
            fo[m] = l[d.argmin(1)]
        return fo.reshape(out.shape) * np.sign(P[..., 1])

    def line(self, *fs, w=.005, depth=.7, dark=.75):
        """joints between panels along the outlines of regions or along skin.trace(...)"""
        for f in fs:
            f = f if isinstance(f, F) else wire(f)
            for r, c, P, N, d in self.near(f, w, True):
                k = np.clip(1.2 - np.abs(d) / max(w * .6, self.px * .8), 0, 1).astype(F4)
                self.hi[r, c] = np.minimum(self.hi[r, c], -depth * k)
                self.wash[r, c] = np.maximum(self.wash[r, c], dark * k)
        return self

    def rivets(self, *fs, pitch=.035, r=.0045, side=.018, high=.45, rows=1, gap=.03):
        """rows of rivets inside the outline of regions, side metres from it (side=0: on the line itself), or along skin.trace(...)"""
        for f in fs:
            if not isinstance(f, F):
                for l in f:
                    self.dots(l.dense(pitch)[2], r, high)
                continue
            for k in range(rows):
                for l in self.skin.lines(f, -(side + gap * k) if side + gap * k else 0, tol=.003):
                    self.dots(l.dense(pitch)[2], r, high)
        return self

    def dots(self, st, r, high=.45, dark=.3):
        """round heads of radius r metres at index coordinates"""
        s, st = self.skin, A(st, float).reshape(-1, 2)
        e = A(((.5, 0), (0, .5)))
        mx = np.maximum(np.linalg.norm(s.ev(st + e[0]) - s.ev(st - e[0]), axis=1) * s.S / self.w, 1e-6)
        my = np.maximum(np.linalg.norm(s.ev(st + e[1]) - s.ev(st - e[1]), axis=1) * s.T / self.h, 1e-6)
        x, y = st[:, 0] / s.S * self.w - .5, (st[:, 1] % s.T) / s.T * self.h - .5
        kx, ky = np.minimum(np.ceil(r / mx + 1), 9).astype(int), np.minimum(np.ceil(r / my + 1), 12).astype(int)
        for a, b in set(zip(kx.tolist(), ky.tolist())):
            m = (kx == a) & (ky == b)
            i, j = np.round(x[m]).astype(int), np.round(y[m]).astype(int)
            for dj in range(-b, b + 1):
                for di in range(-a, a + 1):
                    d = np.hypot((i + di - x[m]) * mx[m], (j + dj - y[m]) * my[m])
                    k = np.clip((r - d) / self.px + .5, 0, 1) * np.sqrt(np.clip(1.2 - (d / r) ** 2, 0, 1))
                    ring = np.clip(1 - np.abs(d - r * 1.25) / max(self.px, r * .4), 0, 1) * dark
                    ii, jj = np.clip(i + di, 0, self.w - 1), (j + dj) % self.h
                    np.maximum.at(self.hi, (jj, ii), (k * high).astype(F4))
                    np.maximum.at(self.wash, (jj, ii), ring.astype(F4))
        return self

    def panel(self, f, rivets=True, w=.005, tone=.05, fasteners=0, seed=0, pitch=.04, high=0.0):
        """access panel: joint, rivets, a slightly different shade. fasteners: number of quarter-turn screws; high: millimetres it stands out"""
        self.line(f, w=w)
        if rivets:
            self.rivets(f, pitch=pitch)
        q = np.random.default_rng(seed + int(abs(f(self.bP[::7, ::7], self.bN[::7, ::7])).sum()) % 9999).uniform(-1, 1)
        for r, c, P, N, d in self.near(f):
            k = np.clip(-d / self.px + .5, 0, 1).astype(F4)
            self.col[r, c] *= 1 + (q * tone * k)[:, None]
            if high:
                self.hi[r, c] += high * k
        if fasteners:
            for l in self.skin.lines(f, -.022):
                L = np.linalg.norm(np.diff(np.concatenate([l.P, l.P[:1]]), axis=0), axis=1).sum()
                self.dots(l.dense(L / fasteners)[2], .009, .3, .55)
        return self

    def mark(self, art, u, v, size, view="both", turn=0.0, worn=.12, rough=None):
        """an insignia or text (livery.insignia, livery.text, rings, stripes ... or a name of livery.INSIGNIA) with its centre at (u, v), size metres high, readable from the view"""
        if view == "both":
            self.mark(art, u, v, size, "left", turn, worn, rough)
            return self.mark(art, u, v, size, "right", -turn if isinstance(turn, (int, float)) else turn, worn, rough)
        art = lv.insignia(art) if isinstance(art, str) else art
        U, V, D = axes(view)
        R = np.cross(V, D)                                      # to the right as the viewer sees it
        a = math.radians(turn)
        X, Y = R * math.cos(a) + V * math.sin(a), V * math.cos(a) - R * math.sin(a)
        c0 = U * u + V * v
        f = F(lambda P, N: np.maximum(np.maximum(np.abs((P - c0) @ X) - art.w * size / 2 - .02, np.abs((P - c0) @ Y) - size / 2 - .02), (.05 - N @ D) * .4), 0)
        for r, c, P, N, d in self.near(f):
            q, k = art.draw((P - c0) @ X / size, (P - c0) @ Y / size, self.px * 1.3 / size)
            if worn:
                n = noise(P, .05, 11, 4)
                k = k * (1 - step01(n, .80 - worn, .86 - worn) * .85)
            self.lay(r, c, k, q, rough)
        return self

    def text(self, txt, u, v, size, color="#c9c9bd", view="both", turn=0.0, worn=.12, **kw):
        """words, size metres high, centre at (u, v); options of livery.letters: stroke, width, gap, stencil, slant"""
        return self.mark(lv.text(txt, color, **{**dict(stroke=.16, width=.6, cut=False), **kw}), u, v, size, view, turn, worn)

    def soot(self, pts, w0=.15, w1=.5, strength=.7, color="#191613", rough=.85, seed=0):
        """smoke, oil or exhaust carried along 3D points, widening from w0 to w1"""
        Q = A(pts, float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])

        def fn(P, N, full=False):
            best, at = np.full(P.shape[:-1], 1e9), np.zeros(P.shape[:-1])
            for q, e, a in zip(Q[:-1], np.diff(Q, axis=0), s):
                t = np.clip((P - q) @ e / (e @ e), 0, 1)
                d = np.linalg.norm(P - q - t[..., None] * e, axis=-1)
                m = d < best
                best, at = np.where(m, d, best), np.where(m, a + t * np.linalg.norm(e), at)
            t = at / s[-1]
            return (best, t) if full else best - (w0 + (w1 - w0) * t) * 1.6
        d0 = Q[-1] - Q[0]
        d0 = np.abs(d0) / np.linalg.norm(d0)
        for r, c, P, N, d in self.near(F(fn, 0)):
            b, t = fn(P, N, True)
            k = np.exp(-(b / (w0 + (w1 - w0) * t)) ** 2 * 1.5) * (1 - t) ** .8 * strength
            k *= .45 + .9 * noise(P, .03 + d0 * .7, seed + 9, 3)
            self.lay(r, c, k, color, rough)
        return self

    def bare(self, f, amount=.5, color="#9c9d99", primer=None, size=.04, seed=0, reach=.10):
        """paint chipped down to the metal round the outline of a region (door sills, steps, edges)"""
        for r, c, P, N, d in self.near(f, reach, True):
            k = np.clip(1 - np.abs(d) / reach, 0, 1) * (.25 + .4 * amount) + noise(P, size, seed + 21, 4)
            if primer:
                self.lay(r, c, step01(k, 1.0, 1.04) * .9, primer, .6)
            self.lay(r, c, step01(k, 1.03 if primer else .98, 1.07 if primer else 1.02), color, .38, .9)
        return self

    def grille(self, f, step=.03, slope=1.0, along="z", depth=6.0, color=None):
        """louvres drawn on the skin (for real slots use the function louvres)"""
        ax = "xyz".index(along)
        for r, c, P, N, d in self.near(f):
            k = np.clip(-d / .008, 0, 1)
            t = (P[:, ax] / step) % 1
            self.hi[r, c] = self.hi[r, c] * (1 - k) + k * (t - .5) * depth * .5
            self.wash[r, c] = np.maximum(self.wash[r, c], k * step01(t, .35, .0))
        return self

    def material(self):
        """makes the textures (once) and registers the material"""
        if self.done:
            return self.done
        s, o = self.skin, dict(fade=.35, dirt=.35, streak=.3, chips=.3, wobble=.35, coat=0.0, soil="#6b5a44", low=(.45, 1.1))
        o.update(self.opt)
        self.col *= (1 - np.clip(self.wash, 0, 1) * .72)[..., None]
        name = "coat:" + s.name
        c = lv.image(name + "_col", self.col, True)
        d = lv.image(name + "_dat", np.stack([self.rough, self.metal, np.clip(self.hi / 6 + .5, 0, 1)], -1), False, np.random.default_rng(1))
        self.col = self.rough = self.metal = self.hi = self.wash = None
        mat.define(name, lambda nm: coat(nm, c, d, **o))
        COATS.add(name)
        self.done = name
        return name


# ---------------------------------------------------------------- materials of our own
U7 = 1 / .1346                                                  # the attribute rest holds 13.46 cm units, so all patterns of mat.py have their true size


def coat(name, col, dat, fade=.35, dirt=.35, streak=.3, chips=.3, wobble=.35, coat=0.0, soil="#6b5a44", low=(.45, 1.1)):
    """aircraft paint over the textures of a canvas: bleached clouds, rain streaks, dust from below, chipped edges, slightly buckled sheets"""
    n = mat.Net(name)
    uv = n.put("ShaderNodeUVMap", {"uv_map": "UVMap"})

    def tex(im, kind="Linear"):
        t = n.t.nodes.new("ShaderNodeTexImage")
        t.image, t.extension, t.interpolation = im, "EXTEND", kind
        n.t.links.new(uv, t.inputs[0])
        return t.outputs[0]
    c = tex(col)
    ro, me = (n.put("ShaderNodeSeparateColor", None, k, Color=tex(dat)) for k in range(2))
    hi = n.put("ShaderNodeSeparateColor", None, 2, Color=tex(dat, "Cubic"))
    z = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("rest"))
    big, mid, fine = n.noise(.16, 5, .6), n.noise(1.1, 6, .7, seed=1), n.noise(9, 5, .75, seed=2)
    c = n.mix(n.math("MULTIPLY", n.ramp(big, .35, .7), fade * .55), c, n.mix(.5, c, mat.rgb("#a39f90")))
    c = n.mix(n.math("MULTIPLY", n.ramp(mid, .42, .7), .26), c, n.mix(1.0, c, (.45, .44, .42), "MULTIPLY"))
    c = n.mix(n.math("MULTIPLY", n.ramp(fine, .55, .8), .13), c, n.mix(.6, c, mat.rgb("#c5c0b0")))
    st = n.noise(1.0, 5, .7, vec=n.rest((1.9, 1.9, .10), 3))
    c = n.mix(n.math("MULTIPLY", n.ramp(st, .50, .74), streak * .6), c, n.mix(.75, c, mat.rgb("#2a241c")))
    st = n.noise(1.0, 5, .7, vec=n.rest((1.5, 1.5, .08), 8))
    c = n.mix(n.math("MULTIPLY", n.ramp(st, .55, .8), streak * .45), c, n.mix(.6, c, mat.rgb("#b8ad98")))
    lo = n.math("MULTIPLY", n.ramp(z, low[1] * U7, low[0] * U7, 0, 1), n.ramp(n.noise(.7, 6, .7, seed=5), .3, .65, .35, 1))
    c = n.mix(n.math("MULTIPLY", lo, dirt), c, mat.rgb(soil))
    ch = n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .10, .5), n.ramp(n.noise(5, 6, .78, seed=4), .42, .58)), chips, clamp=True)
    c = n.mix(ch, c, mat.rgb("#8d8c86"))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .5), .5), c, (.012, .011, .010))
    r = n.math("ADD", ro, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", mid, .5), .22), n.math("MULTIPLY", n.math("ADD", lo, 0), dirt * .3)), clamp=True)
    m = n.math("MAXIMUM", me, n.math("MULTIPLY", ch, .8))
    nm = n.bump(n.noise(.42, 2, .5, seed=6), wobble * .5, .10)
    nm = n.bump(hi, 1.0, .0135 * 6 / 1.3, nm)
    nm = n.bump(fine, .05, .01, nm)
    return n.finish(c, r, m, nm, tint=False, Specular_IOR_Level=.45, Coat_Weight=coat, Coat_Roughness=.12)


def pane(name, color="#dfeae6", dark=.10, dirt=.07, rough=.05, shine=.5):
    """thin clear sheet: see-through with reflections, dust near the rims"""
    n = mat.Net(name)
    c = mat.shade(mat.rgb(color), 1 - dark)
    t = n.put("ShaderNodeBsdfTransparent", Color=c)
    g = n.put("ShaderNodeBsdfGlossy", Color=(1, 1, 1), Roughness=rough)
    bf = n.put("ShaderNodeNewGeometry", None, "Backfacing")
    fr = n.put("ShaderNodeFresnel", IOR=n.ramp(bf, 0, 1, 1.55, 1 / 1.55, False))       # the same reflection from both sides
    a = n.put("ShaderNodeMixShader", None, 0, i0=n.math("MULTIPLY", fr, shine, clamp=True), i1=t, i2=g)
    d = n.put("ShaderNodeBsdfDiffuse", Color=mat.rgb("#a59c84"))
    k = n.math("MULTIPLY", n.ramp(n.noise(.5, 7, .7, seed=2), .35, .8), dirt, clamp=True)
    s = n.put("ShaderNodeMixShader", None, 0, i0=k, i1=a, i2=d)
    n.t.links.new(s, n.out.inputs[0])
    return n.m


mat.define("pane", pane)
mat.define("pane_dark", lambda n: pane(n, "#9fb0a8", .35))
mat.define("pane_green", lambda n: pane(n, "#7fa889", .30))


mat.define("alloy", "alu rough=.52 tarnish=.55 wear=.15")
mat.define("forged", "steel rough=.46 tarnish=.45 wear=.2")

# ---------------------------------------------------------------- small hardware
V = lambda *p: A(p, float)


def star(part, n, a0=0.0):
    """n copies round the z axis"""
    return join([part.rot("z", a0 + 360 * k / n) for k in range(n)])


def at(part, p, x=(1, 0, 0), up=(0, 0, 1)):
    """puts a part modelled at the origin along +X to p, looking along x"""
    return part.aim(A(p, float), A(p, float) + A(x, float), up)


def bolt(p, n=(0, 0, 1), r=.012, h=.6, mat="iron", washer=True):
    """hexagon bolt head at p looking along n"""
    b = lathe([(r, 0), (r, r * h * 1.2), (0, r * h * 1.3)], 6, mat).flat()
    if washer:
        b = b + lathe([(r * 1.5, 0), (r * 1.5, r * .2), (r * .8, r * .2)], 10, mat)
    return b.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)).aim(A(p, float), A(p, float) + A(n, float), (1, 0, 0) if abs(A(n)[2]) > .9 else (0, 0, 1))


def bolts(r, n, rb=.008, z=0.0, mat="iron", a0=0.0):
    """ring of bolts on the xy plane"""
    b = bolt((r, 0, z), (0, 0, 1), rb, mat=mat, washer=False)
    return star(b, n, a0)


def rod(a, b, r=.012, mat="alloy", eye=1.9, neck=.5, up=(0, 0, 1), end="forged"):
    """push rod with adjustable eye ends"""
    a, b = A(a, float), A(b, float)
    L = np.linalg.norm(b - a)
    q = min(L * .2, r * 6)
    p = lathe([(r * neck, 0), (r * neck, q * .6), (r, q * .7), (r, L - q * .7), (r * neck, L - q * .6), (r * neck, L)], 9, mat, "x")
    if eye:
        e = lathe([(r * .7, -r * .7), (r * eye, -r * .55), (r * eye, r * .55), (r * .7, r * .7)], 9, end) + lathe([(0, -r * 1.3), (r * .7, -r * 1.3), (r * .7, r * 1.3), (0, r * 1.3)], 6, "iron")
        p = p + e + e.move(L)
    return p.aim(a, b, up)


def strut(a, b, r=.03, flat=1.0, mat="paint", ends=.7, up=(1, 0, 0), seg=14):
    """fairing tube from a to b (flat > 1: streamlined, that many times deeper along `up`) with fork ends"""
    a, b = A(a, float), A(b, float)
    p = sweep(a + (b - a) * np.array([0, .02, .07, .5, .93, .98, 1.0])[:, None], ring(seg, 1.0, ry=flat) * r, mat, up=up, scale=np.array([.55, .6, 1, 1, 1, .6, .55]))
    if ends:
        k = r * ends
        e = plate([(-1.5 * k, 0), (-1.1 * k, 1.1 * k), (0, 1.5 * k), (3 * k, 1.1 * k), (3 * k, -1.1 * k), (0, -1.5 * k), (-1.1 * k, -1.1 * k)], k * .8, "forged") + bolt((0, k * .4, 0), (0, 1, 0), k * .6, washer=False) + bolt((0, -k * .4, 0), (0, -1, 0), k * .6, washer=False)
        p = p + e.aim(a, b, up) + e.aim(b, a, up)
    return p


def hose(pts, r=.012, mat="rubber", n=None, clips=0):
    """cable, pipe or hose through points"""
    P = path(pts, n or max(6, int(np.linalg.norm(np.diff(A(pts, float), axis=0), axis=1).sum() / .05)))
    p = tube(P, r, 8, mat)
    for k in range(clips):
        i = int((k + .5) / clips * (len(P) - 1))
        p = p + tube(P[i:i + 2], r * 1.5, 8, "alloy")
    return p


def coil(a, b, r, wire, turns, mat="forged"):
    t = np.linspace(0, 1, int(turns * 12) + 1)
    L = np.linalg.norm(A(b, float) - A(a, float))
    return tube(np.stack([t * L, r * np.cos(t * turns * 2 * np.pi), r * np.sin(t * turns * 2 * np.pi)], 1), wire, 6, mat).aim(a, b)


def tin(x, y, z, mat="alloy", b=.008, center=True):
    """box with chamfered edges, 44 triangles"""
    h = A((x, y, z), float) / 2
    b = min(b, h.min() * .8)
    s = A([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    v = np.concatenate([s * (h - b + b * A([a == q for a in range(3)], float)) for q in range(3)])          # corner c on the face of axis q: 8 q + c
    c = lambda i, j, k: 4 * i + 2 * j + k
    f = []
    for q in range(3):
        for a in (0, 1):
            f.append([8 * q + c(*[a if w == q else e[0] if w == (q + 1) % 3 else e[1] for w in range(3)]) for e in ((0, 0), (1, 0), (1, 1), (0, 1))[::1 if a else -1]])
        for a in (0, 1):
            for d in (0, 1):                                    # edges along axis q
                w1, w2 = (q + 1) % 3, (q + 2) % 3
                k = lambda e: c(*[e if w == q else a if w == w1 else d for w in range(3)])
                g = [8 * w1 + k(0), 8 * w1 + k(1), 8 * w2 + k(1), 8 * w2 + k(0)]
                f.append(g[::1 if a != d else -1])
    for i in range(8):
        g = [i, 8 + i, 16 + i]
        f.append(g if s[i].prod() > 0 else g[::-1])
    p = Part(v if center else v + (x / 2, 0, z / 2), f, mat=mat)
    n = np.array([0, 1, 2] * 9)[A([g[0] // 8 for g in f])][np.repeat(np.arange(len(f)), np.diff(p.fs))]
    P = p.v[p.lv]
    p.uv = np.stack([np.where(n == 0, P[:, 1], P[:, 0]), np.where(n == 2, P[:, 1], P[:, 2])], 1)
    return p


def plate(outline, thick=.05, mat="forged", holes=(), bevel=0.0, plane="xz", center=True, seg=1):
    """core.plate with a simple chamfer"""
    return _plate(outline, thick, mat, holes, bevel, plane, center, seg)


def louvres(n, w, h, d=.02, mat="paint", gap=.35):
    """n slats on the xy plane, w along y, h along x in all, standing out by d (use Skin.on to place them)"""
    s = h / n
    o = [(0, -.004), (s * (1 - gap), -.004), (s * (1 - gap) + .004, d * .15), (0, d), (-.004, d * .8)]
    p = plate(o, w, mat).move(-h / 2)
    e = plate([(-.006, -.004), (h + .002, -.004), (h + .002, d * .35), (0, d * .5)], .006, mat).move(-h / 2)
    return join([p.move(s * k) for k in range(n)] + [e.move(0, w / 2), e.move(0, -w / 2)])


def mesh_screen(outline, step=.03, r=.0025, mat="forged", frame=.012, dome=0.0):
    """wire screen on the xy plane inside an outline, with a frame; dome: bulge in the middle"""
    o = A(outline, float)
    f = sd_poly(o)
    lo, hi = o.min(0), o.max(0)
    c, s = (lo + hi) / 2, (hi - lo) / 2
    lift = lambda x, y: dome * np.clip(1 - ((x - c[0]) / s[0]) ** 2, 0, 1) * np.clip(1 - ((y - c[1]) / s[1]) ** 2, 0, 1)
    out = [tube(np.c_[o, lift(*o.T)], frame / 2, 6, mat, closed=True)]
    for ax in (0, 1):
        for q in np.arange(lo[ax] + step / 2, hi[ax], step):
            t = np.linspace(lo[1 - ax], hi[1 - ax], 60)
            x, y = (np.full(60, q), t) if ax == 0 else (t, np.full(60, q))
            i = np.nonzero(f(x, y) < 0)[0]
            if len(i) > 1:
                i = i[np.unique(np.linspace(0, len(i) - 1, 9 if dome else 2).astype(int))]
                out.append(tube(np.stack([x[i], y[i], lift(x[i], y[i]) + (.5 - ax) * r], 1), r, 4, mat))
    return join(out)


# ---------------------------------------------------------------- blades and rotors
def blade(r0, r1, chord, thick=.12, twist=-7, pitch=7, cone=2.5, bend=0.0, mat="paint #33352e rough=.6 wear=.2", edge="steel rough=.45", bands=(), lead=.27, n=22, doubler=0.0, cut=(0, .5), tab=True, tip=True):
    """rotor blade along +X, leading edge +Y (for a rotor turning left seen from above). chord: number or [(radius, chord), ...]; twist, pitch: degrees root to tip and at 75 %;
    cone: degrees up; bend: metres up at the tip (negative: drooping); edge: erosion strip on the outer nose; bands: [(from r, to r, material), ...]; doubler: length of the thick root plates;
    cut: (length, share of the chord) where the trailing edge is cut back at the root; tab: trim tab"""
    R = r1
    x = np.unique(np.round(np.concatenate([np.linspace(r0, r1, n), [q for b in bands for q in b[:2]], [r0 + doubler * f + e for f in (.5, 1) for e in (0, .01)] if doubler else [], [r0 + cut[0], r0 + (r1 - r0) * .45]]), 4))
    x = x[(x >= r0) & (x <= r1)]
    ch = np.full(len(x), chord, float) if np.isscalar(chord) else np.interp(x, *zip(*chord))
    k = 1 + (.10 * (x < r0 + doubler * .5 + .005) + .10 * (x < r0 + doubler + .005)) * bool(doubler)
    if tip:
        d = thick * ch[-1]
        x = np.concatenate([x, r1 + d * A((.3, .55, .65))])
        ch, k = np.concatenate([ch, ch[-1] * A((.985, .95, .90))]), np.concatenate([k, (.85, .5, .05)])
    c, y = profile(12, .06)
    C, Y = np.concatenate([c[::-1], c[1:-1]]), np.concatenate([y[::-1], -y[1:-1]])
    a = np.radians(pitch + twist * (x / R - .75))[:, None]
    sh = np.clip(cut[1] + (1 - cut[1]) * (x - r0) / cut[0], 0, 1) if cut[0] else np.ones(len(x))
    u, v = (lead - C * sh[:, None]) * ch[:, None], Y * thick * (ch * k)[:, None]
    P = np.stack([np.repeat(x[:, None], len(C), 1), u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)], -1)
    p = grid(P, wrap=True, mat=mat, caps=True)
    m = p.centers()
    q = np.repeat(np.arange(len(x) - 1), len(C))
    cc = np.tile((C + np.roll(C, -1)) / 2, len(x) - 1)
    q, cc = np.append(q, [0] * (len(m) - len(q))), np.append(cc, [.5] * (len(m) - len(cc)))
    for lo, hi, bm in bands:
        p = p.mat(bm, (m[:, 0] > lo) & (m[:, 0] < hi + (.2 if hi >= r1 else 0)))
    if edge:
        p = p.mat(edge, (m[:, 0] > r0 + (r1 - r0) * .45) & (cc < .10) & ~np.any([(m[:, 0] > b[0]) & (m[:, 0] < b[1] + .2) for b in bands] or [np.zeros(len(m), bool)], 0))
    if tab:
        t = r0 + (r1 - r0) * .72
        a = math.radians(pitch + twist * (t / R - .75))
        cb = np.interp(t, x, ch)
        p = p + box((r1 - r0) * .07, .06, .004, "alloy").move(t, (lead - 1) * cb - .02).rot("x", math.degrees(a))
    z = lambda x: np.tan(np.radians(cone)) * x + bend * (x / R) ** 2
    return right(p).bend(lambda P: P + np.stack([0 * P[:, 0], 0 * P[:, 0], z(P[:, 0])], 1))


def swash(z, r=.17, n=2, mast=.05, base=None, arms=3, mat="alloy", ra=None):
    """swash plate round the mast at height z -> (turning part, fixed part). n: rods going up; base: height of the roof for the fixed actuator rods"""
    ra = ra or r * 1.25
    up = lathe([(r * .62, .012), (r * .9, .012), (r, .022), (r, .045), (r * .9, .055), (r * .62, .055)], 28, mat) + star(tin(ra - r * .9, .035, .024, mat, .005, center=False).move(r * .85, 0, .022) + bolt((ra - .015, 0, .046), r=.010), n)
    up = up + lathe([(mast * 1.02, -.06), (mast * 1.5, -.05), (mast * 1.5, .02), (r * .62, .03), (r * .62, .055), (mast * 1.6, .07), (mast * 1.4, .14), (mast * 1.02, .15)], 24, "forged")
    lo = lathe([(r * .6, -.035), (r * 1.02, -.035), (r * 1.08, -.025), (r * 1.08, 0), (r * 1.0, .008), (r * .6, .008)], 28, "paint #54584a") + star(tin(.06, .04, .028, "paint #54584a", .005, center=False).move(r, 0, -.03), arms, 30)
    if base is not None:
        lo = lo + star(rod((r + .045, 0, -.02), (r + .06, .02, base - z), .013), arms, 30) + lathe([(mast * 1.6, base - z), (mast * 1.6, -.06)], 20, "forged")
        a, b, c = V(-r, 0, -.02), V(-r - .10, 0, (base - z) * .5), V(-r * .6, 0, (base - z) * .95)
        lo = lo + rod(a, b, .014, "iron", up=(0, 1, 0)) + rod(b, c, .014, "iron", up=(0, 1, 0))
    return up.move(0, 0, z), lo.move(0, 0, z)


def head_bell(z, base, bolt_r=.74, bar=2.756, mast=.045, plate_z=None, k=1.0, mat="alloy", dark="park", chord=.53, bar_mat="paint #3b3d33"):
    """two-bladed see-saw head of Bell -> (turning part, fixed part). z: height of the hub, base: roof, bolt_r: radius of the blade bolts, k: thickness of the parts,
    bar: length of the stabiliser bar (0 = none)"""
    zs = plate_z or base + .16
    top = z + (.24 if bar else .10 * k)
    o = lathe([(mast * 1.5, base), (mast * 1.5, base + .05), (mast * 1.2, base + .08), (mast, base + .10), (mast, top), (mast * .6, top + .02), (0, top + .02)], 20, "forged")
    y = [(-.56, .05), (-.50, .075), (-.22, .085), (-.13, .125), (.13, .125), (.22, .085), (.50, .075), (.56, .05)]
    e, q = bolt_r + .085 * k, bolt_r / .74                      # e: end of the grips, q: lengths along the blade
    hub = plate([(a * q, -b * k) for a, b in y] + [(a * q, b * k) for a, b in y[::-1]], .07 * k, dark, plane="xy", bevel=.012 * k) + tin(.17 * k, .16 * k, .15 * k, dark, .02 * k)
    hub = hub + cyl(.04 * k, .34 * k, 16, "forged", "y", .006 * k).move(0, -.17 * k) + cyl(mast * 1.9, .05 * k, 6, "forged", bevel=.004).move(0, 0, .075 * k)
    hub = hub + (tin(.12 * k, .045 * k, .12 * k, mat, .014 * k).move(0, .145 * k) + join([bolt((s * .038 * k, .145 * k, .06 * k), r=.010 * k) for s in (-1, 1)])).both("y")
    side = lathe([(.05 * k, .17 * q), (.085 * k, .175 * q), (.094 * k, .19 * q), (.094 * k, .24 * q), (.078 * k, .25 * q), (.078 * k, .40 * q), (.09 * k, .41 * q), (.09 * k, .45 * q), (.07 * k, .47 * q), (.05 * k, .48 * q)], 22, mat, "x")
    fork = plate([(.40 * q, -.075 * k), (.50 * q, -.10 * k), (e - .10 * k, -.088 * k), (e - .02 * k, -.05 * k), (e, 0), (e - .02 * k, .05 * k), (e - .10 * k, .088 * k), (.50 * q, .10 * k), (.40 * q, .075 * k)], .022 * k, mat, plane="xy", bevel=.005 * k)
    side = side + fork.move(0, 0, .052 * k) + fork.move(0, 0, -.052 * k) + cyl(.034 * k, .16 * k, 16, "forged", bevel=.004 * k).move(bolt_r, 0, -.08 * k) + bolt((bolt_r, 0, .08 * k), r=.03 * k) + bolt((bolt_r, 0, -.08 * k), (0, 0, -1), .03 * k)
    side = side + tin(.12 * k, .07 * k, .05 * k, mat, .01 * k).move(.55 * q, -.115 * k) + rod((.58 * q, -.15 * k, 0), (bolt_r + .36 * q, -.62 * chord, 0), .015 * k, "forged") + tin(.10 * k, .04 * k, .06 * k, "forged", .006 * k).move(bolt_r + .37 * q, -.62 * chord)          # drag brace
    side = side + plate([(.24 * q, .06 * k), (.34 * q, .07 * k), (.33 * q, .20 * k), (.27 * q, .30 * k), (.23 * q, .30 * k), (.22 * q, .20 * k)], .03 * k, mat, plane="xy", bevel=.006 * k) + bolt((.25 * q, .28 * k, .015 * k), r=.012 * k)
    horn = V(.25 * q, .28 * k, .03 * k)
    hub = hub + side + side.rot("z", 180)
    turn, fixed = swash(zs, .15 * k, 2, mast, base)
    if not bar:
        r = rod((.17 * k, .10 * k, zs + .04), horn + (0, 0, z), .013 * k, up=(0, 1, 0))
        return o + hub.move(0, 0, z) + turn + r + r.rot("z", 180), fixed
    zb, L = .17, bar / 2
    b = tube(path([(.09, .22, 0), (.09, -.22, 0), (0, -.27, 0), (-.09, -.22, 0), (-.09, .22, 0), (0, .27, 0)], 36, True), .016, 8, dark, closed=True) + cyl(.018, .30, 12, "forged", "x", .003).move(-.15) + lathe([(mast, -.05), (.07, -.045), (.07, .045), (mast, .05)], 18, dark)
    arm = lathe([(0, .24), (.02, .24), (.02, .27), (.0165, .28), (.0165, L - .17), (.02, L - .16), (.046, L - .12), (.05, L - .08), (.042, L - .03), (.02, L), (0, L)], 14, bar_mat, "x").rot("z", 90)
    lev = plate([(-.05, -.02), (.10, -.026), (.24, -.014), (.24, .014), (.10, .026), (-.05, .02)], .02, mat, plane="xy", bevel=.004).move(.05, .20) + bolt((.05, .20, .01))
    b = arm + arm.rot("z", 180) + b + lev + lev.rot("z", 180)
    zd = z - .42                                                # two dampers below the hub
    damp = lathe([(mast, -.05), (.066, -.045), (.066, .045), (mast, .05)], 18, dark) + (tin(.07, .15, .05, dark, .01).move(0, .12) + cyl(.045, .10, 18, mat, "x", .008).move(-.05, .19) + plate([(0, -.014), (.13, -.009), (.13, .009), (0, .014)], .012, "forged", plane="xy").move(.05, .19)).both("y")
    r = join([rod((.28, .20, z + zb), horn + (0, 0, z), .010, up=(0, 1, 0)), rod((.17, .19, zd), (.13, .20, z + zb - .01), .009, up=(0, 1, 0)), rod((.16, .10, zs + .04), (.03, .20, z + zb), .013, "alloy", up=(0, 1, 0))])
    return o + hub.move(0, 0, z) + b.rot("x", 4).move(0, 0, z + zb) + turn + damp.move(0, 0, zd) + r + r.rot("z", 180), fixed


def head_hinged(n, z, base, e1=.13, e2=.30, root=.75, k=1.0, mast=.05, damper="cylinder", cap="dome", mat="alloy", dark="iron", rods="alloy", plate_z=None, cone=2.5, ring_r=.2, sleeve="round"):
    """full articulated head -> (turning part, fixed part). n blades; e1, e2: radii of flapping and drag hinges; root: where the blades begin; k: thickness of all parts;
    damper: cylinder, drum (flat friction drum on top, Mil), cables (rods from blade to blade, Alouette), none; cap: dome, ring (lifting eye), plate; sleeve: round, box"""
    zs = plate_z or base + .18
    s = .5 * k
    lobe = []
    for j in range(n):
        a = 2 * np.pi * j / n
        for r, t in ((e1 + .055 * k, -.055 * k), (e1 + .055 * k, .055 * k), (e1 * .62 + .03 * k, None)):
            b = a + (math.atan2(t, r) if t is not None else np.pi / n)
            lobe.append((math.cos(b) * math.hypot(r, t or 0), math.sin(b) * math.hypot(r, t or 0)))
    pl = plate(lobe, .02 * k, mat, plane="xy", bevel=.004 * k)
    hub = pl.move(0, 0, .055 * k) + pl.move(0, 0, -.055 * k) + lathe([(mast, -.13 * k), (e1 * .62, -.12 * k), (e1 * .66, .10 * k), (mast * 1.2, .12 * k), (mast * 1.2, .15 * k)], 24, mat)
    hub = hub + lathe([(mast * 1.5, base), (mast * 1.5, base + .06), (mast, base + .10), (mast, z - .1 * k)], 20, "forged").move(0, 0, -z)
    if cap == "dome":
        hub = hub + lathe([(e1 * .74, .066 * k), (e1 * .76, .10 * k), (e1 * .66, .17 * k), (e1 * .4, .215 * k), (0, .23 * k)], 24, mat) + bolts(e1 * .70, 8, .008 * k, .085 * k)
    elif cap == "ring":
        hub = hub + lathe([(mast * 1.6, .066 * k), (mast * 1.6, .13 * k), (mast * 1.2, .16 * k), (0, .16 * k)], 6, "forged") + tube(np.stack([.045 * k * np.cos(np.linspace(0, 6.28, 17)[:-1]), 0 * np.arange(16), .20 * k + .045 * k * np.sin(np.linspace(0, 6.28, 17)[:-1])], 1), .011 * k, 6, "forged", closed=True)
    else:
        hub = hub + cyl(e1 * .7, .03 * k, 24, mat, bevel=.005).move(0, 0, .066 * k) + bolts(e1 * .5, 6, .010 * k, .096 * k)
    arm = [cyl(.024 * k, .17 * k, 14, "forged", "y", .003).move(e1, -.085 * k), bolt((e1, .085 * k, 0), (0, 1, 0), .022 * k), bolt((e1, -.085 * k, 0), (0, -1, 0), .022 * k)]
    link = [tin(e2 - e1 + .03 * k, .085 * k, .085 * k, dark, .012 * k).move((e1 + e2) / 2), cyl(.026 * k, .19 * k, 14, "forged", "z", .003).move(e2, 0, -.095 * k), bolt((e2, 0, .095 * k), r=.026 * k), bolt((e2, 0, -.095 * k), (0, 0, -1), .026 * k)]
    fork = plate([(-.05 * k, -.045 * k), (.02 * k, -.055 * k), (.14 * k, -.05 * k), (.14 * k, .05 * k), (.02 * k, .055 * k), (-.05 * k, .045 * k)], .02 * k, mat, plane="xy", bevel=.004 * k).move(e2)
    link += [fork.move(0, 0, .058 * k), fork.move(0, 0, -.058 * k)]
    q0, q1 = e2 + .10 * k, root + .02
    L = q1 - q0
    if sleeve == "round":
        link.append(lathe([(.03 * k, q0), (.062 * k, q0), (.068 * k, q0 + .02 * k), (.068 * k, q0 + L * .18), (.054 * k, q0 + L * .22), (.05 * k, q0 + L * .62), (.062 * k, q0 + L * .66), (.066 * k, q0 + L * .74), (.05 * k, q0 + L * .80), (.045 * k, q1)], 20, mat, "x"))
        link.append(bolts(.052 * k, 8, .007 * k).xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)).move(q0 + L * .745))
    else:
        link.append(tin(L * .8, .10 * k, .075 * k, mat, .015 * k).move(q0 + L * .4))
    f2 = plate([(root - .16 * k, -.05 * k), (root - .05 * k, -.075 * k), (root + .12 * k, -.075 * k), (root + .15 * k, -.05 * k), (root + .15 * k, .05 * k), (root + .12 * k, .075 * k), (root - .05 * k, .075 * k), (root - .16 * k, .05 * k)], .016 * k, dark, plane="xy", bevel=.004 * k)
    link += [f2.move(0, 0, .036 * k), f2.move(0, 0, -.036 * k)] + [bolt((root + x * k, y * k, .044 * k), r=.013 * k) + bolt((root + x * k, y * k, -.044 * k), (0, 0, -1), .013 * k) for x, y in ((.01, .035), (.01, -.035), (.10, .035), (.10, -.035))]
    hx = q0 + L * .3
    link += [plate([(hx - .04 * k, .03 * k), (hx + .04 * k, .03 * k), (hx + .025 * k, .17 * k), (hx - .025 * k, .17 * k)], .028 * k, dark, plane="xy", bevel=.005 * k)]
    if damper == "drum":
        link.append(lathe([(.03 * k, .10 * k), (.125 * k, .10 * k), (.135 * k, .11 * k), (.135 * k, .165 * k), (.12 * k, .18 * k), (.05 * k, .185 * k), (.05 * k, .205 * k), (0, .205 * k)], 28, mat).move(e2) + bolts(.105 * k, 10, .008 * k, .18 * k).move(e2) + tin(.16 * k, .04 * k, .03 * k, dark, .006).move(e2 + .12 * k, -.09 * k, .13 * k))
    link = join(link).rot("y", -cone, (e1, 0, 0))
    one = join(arm) + link
    if damper == "cylinder":
        a, b = V(e1 * .75, -.16 * k, .0), V(q0 + L * .5, -.075 * k, .0) + (0, 0, math.tan(math.radians(cone)) * (q0 + L * .5 - e1))
        one = one + strut_cyl(a, b, .026 * k) + tin(.07 * k, .08 * k, .05 * k, dark, .01 * k).move(e1 * .75, -.12 * k) + tin(.05 * k, .05 * k, .04 * k, dark, .008 * k).move(*(b + (0, .02 * k, 0)))
    if damper == "cables":
        r = q0 + L * .55
        zz = math.tan(math.radians(cone)) * (r - e1)
        p0, p1 = V(r, .06 * k, zz), V(r * math.cos(2 * np.pi / n), r * math.sin(2 * np.pi / n), zz) + V(math.cos(2 * np.pi / n - np.pi / 2), math.sin(2 * np.pi / n - np.pi / 2), 0) * .06 * k
        one = one + rod(p0, p1, .008 * k, "forged", 2.4) + strut_cyl(p0 + (p1 - p0) * .32, p0 + (p1 - p0) * .68, .017 * k, eye=False) + tin(.05 * k, .13 * k, .03 * k, dark, .006 * k).move(r, 0, zz)
    turn, fixed = swash(zs, ring_r, n, mast, base)
    one = one + rod(V(hx, .155 * k, math.tan(math.radians(cone)) * (hx - e1)), V(ring_r * 1.22 * math.cos(.45), ring_r * 1.22 * math.sin(.45), zs + .04 - z), .013 * k, rods, up=(0, 1, 0))
    turn = turn.rot("z", math.degrees(.45)) + rod(V(-ring_r * .9, 0, zs + .05), V(-mast * 1.5 - .06, 0, zs + .22), .011, "iron", up=(0, 1, 0)) + rod(V(-mast * 1.5 - .06, 0, zs + .22), V(-mast * 1.1, 0, zs + .34), .011, "iron", up=(0, 1, 0)) + lathe([(mast, zs + .30), (mast * 1.4, zs + .31), (mast * 1.4, zs + .37), (mast, zs + .38)], 18, "forged")
    return hub.move(0, 0, z) + star(one, n).move(0, 0, z) + turn, fixed


def strut_cyl(a, b, r, mat="paint #6d7268", rodmat="steel rough=.2", split=.55, eye=True):
    """hydraulic cylinder with piston rod"""
    a, b = A(a, float), A(b, float)
    L = np.linalg.norm(b - a)
    p = lathe([(r * .5, 0), (r * .6, L * .04), (r, L * .06), (r, L * split * .93), (r * 1.12, L * split * .94), (r * 1.12, L * split), (r * .55, L * split + r * .2)], 14, mat, "x") + lathe([(r * .5, L * split), (r * .5, L)], 10, rodmat, "x")
    if eye:
        e = lathe([(r * .4, -r * .6), (r * 1.0, -r * .5), (r * 1.0, r * .5), (r * .4, r * .6)], 12, "iron")
        p = p + e + e.move(L)
    return p.aim(a, b)


def tail_rotor(n=2, r=1.3, chord=.21, root=.22, hub="yoke", mat="paint #33352e rough=.6 wear=.2", bands=(), shaft=.25, pitch=6, twist=0, k=1.0, side=1):
    """tail rotor turning round the y axis, its hub at the origin, on the left (side=1) or right (-1) of the fin; the shaft reaches back by `shaft` metres. hub: yoke (two blades, Bell) or star.
    The blades look the way the game turns them (upper blade backwards)"""
    b = blade(root, r, chord, .12, twist, pitch, 0, 0, mat, bands=bands, n=10, tab=False, lead=.3)
    cuff = lathe([(.02 * k, .05 * k), (.034 * k, .06 * k), (.034 * k, .10 * k), (.026 * k, .11 * k), (.026 * k, root)], 14, "alloy", "x") + join([bolt((root + x * k, 0, .022 * k), r=.011 * k) + bolt((root + x * k, 0, -.022 * k), (0, 0, -1), .011 * k) for x in (0, .06)])
    cuff = cuff + plate([(root - .05 * k, -.03 * k), (root + .07 * k, -.045 * k), (root + .11 * k, -.02 * k), (root + .11 * k, .02 * k), (root + .07 * k, .045 * k), (root - .05 * k, .03 * k)], .045 * k, "alloy", plane="xy", bevel=.006 * k)
    horn = tin(.03 * k, .08 * k, .018 * k, "forged", .004 * k).move(.085 * k, .055 * k) + rod((.085 * k, .085 * k, 0), (.075 * k, .055 * k, .13 * k), .006 * k, "forged", up=(1, 0, 0)) + tin(.09 * k, .02 * k, .014 * k, "forged", .003 * k).move(.045 * k, .055 * k, .125 * k)
    p = star(b + cuff + horn, n) + lathe([(.018 * k, .05 * k), (.018 * k, .10 * k), (.03 * k, .105 * k), (.03 * k, .125 * k), (.018 * k, .13 * k), (.018 * k, .15 * k), (0, .15 * k)], 14, "forged")
    p = p + (tin(.22 * k, .07 * k, .05 * k, "iron", .012 * k) if hub == "yoke" else cyl(.06 * k, .06 * k, 18, "iron", bevel=.01 * k).move(0, 0, -.03 * k)) + lathe([(.026 * k, -shaft), (.026 * k, -.05 * k), (.045 * k, -.045 * k), (.045 * k, -.02 * k), (0, -.02 * k)], 14, "forged")
    p = p.xf(np.stack([V(0, 0, 1), V(-1, 0, 0), V(0, -1, 0)], 1))
    return p.mirror("y") if side > 0 else p


# ---------------------------------------------------------------- landing gear
def skids(x0, x1, y, tubes=((1.7, .45), (-.57, .44)), r=.045, rise=.27, nose=.55, belly=.55, mat="paint", tube_r=.034, shoes=True, step=0.0):
    """skid gear, both sides. x0: tip of the skids, x1: rear end, y: half width; tubes: ((x, height at the belly), ...); belly: half width where the cross tubes meet the belly; rise, nose: curve of the tips; step: half width of a boarding step"""
    P = [(x1, y, r)] + [(x1 + (x0 - nose - x1) * k, y, r) for k in (.33, .66, 1)] + [(x0 - nose * .45, y, r + rise * .22), (x0 - nose * .12, y, r + rise * .72), (x0, y, r + rise)]
    side = tube(path(P, 26), r, 12, mat) + at(lathe([(0, -.012), (r * .8, -.012), (r * 1.04, 0), (r * 1.04, .03)], 14, "forged", "x"), (x1, y, r))
    out = []
    for x, z in tubes:
        side = side + at(lathe([(r * 1.0, -.11), (r * 1.28, -.10), (r * 1.28, .10), (r * 1.0, .11)], 16, mat, "x"), (x, y, r)) + at(lathe([(tube_r * 1.45, 0), (tube_r * 1.45, .07), (tube_r * 1.02, .10)], 14, mat), (x, y, r * 1.6)) + join([bolt((x + s * .08, y + r * 1.25, r), (0, 1, 0), .008) for s in (-1, 1)])
        h = z - r
        q = [(x, y, r), (x, y - .03, r + h * .42), (x, y - (y - belly) * .42, r + h * .80), (x, belly, z)]
        out.append(tube(path(q + [(x, belly * .4, z + .005), (x, -belly * .4, z + .005)] + [(a, -b, c) for a, b, c in q[::-1]], 28), tube_r, 10, mat))
        for s in (1, -1):
            out.append(tin(.11, .05, .10, mat, .01).move(x, s * belly * .86, z) + join([bolt((x + k * .04, s * belly * .86, z - .05), (0, 0, -1), .009) for k in (-1, 1)]))
        if shoes:
            side = side + box(.42, r * 1.15, .012, "forged", .004).move(x, y, .004)
        if step:
            out.append((tin(.16, .22, .022, mat, .006) + join([box(.14, .006, .008, "rubber").move(0, k, .014) for k in np.linspace(-.09, .09, 7)])).move(x, y - .16, r + h * .62).both("y"))
    ring_ = tube(np.stack([.022 * np.cos(np.arange(12) * np.pi / 6), 0 * np.arange(12), .022 * np.sin(np.arange(12) * np.pi / 6)], 1), .006, 6, "forged", closed=True)
    side = side + ring_.move(x0 - nose * .9, y, r * 2.4) + ring_.move(x1 + .12, y, r * 2.4)
    return join(out) + side.both("y")


def wheel(r=.3, w=.14, rim=.52, mat="paint #5c6052 wear=.5", tread="ribs", kind="disc", k=1.0):
    """wheel round the y axis, centre at the origin, outside +y. rim: rim radius / r; tread: ribs, blocks, plain; kind: disc (holes), plain, spokes"""
    a = w / 2
    q = [(rim * r, -a * .72), (rim * r * 1.04, -a * .82), (r * .72, -a * .99), (r * .86, -a * .96), (r * .955, -a * .78)]
    crown = [(r * (1 - .06 * abs(s) ** 2.5), a * .74 * s) for s in np.linspace(-.9, .9, 10)]
    if tread == "ribs":
        crown = [(z - (.028 * r if i % 3 == 1 else 0), y) for i, (z, y) in enumerate(crown)]
    t = lathe(q + crown + [(x, -y) for x, y in q[::-1]], 32, "rubber #1c1b1a rough=.85 bumpy=.25")
    if tread == "blocks":
        b = tin(r * .08, r * .14, a * .62, "rubber #1c1b1a rough=.85", .004)
        t = t + star(b.move(r * .97, 0, a * .40), 20) + star(b.move(r * .97, 0, -a * .40), 20, 9)
    h = lathe([(0, a * .30), (r * .10, a * .30), (r * .13, a * .22), (rim * r * .62, a * .10), (rim * r * .84, a * .30), (rim * r * .90, a * .80), (rim * r * 1.07, a * .86), (rim * r * 1.07, a * .70), (rim * r, a * .60),
               (rim * r, -a * .60), (rim * r * 1.07, -a * .70), (rim * r * 1.07, -a * .86), (rim * r * .9, -a * .80), (rim * r * .84, -a * .2), (0, -a * .2)], 24, mat)
    if kind == "disc":
        h = h + star(lathe([(0, .0), (r * .055, .0)], 12, "rubber #0c0c0c").move(rim * r * .66, 0, a * .135), 6)
    h = h + bolts(rim * r * .42, 8, .0085 * k, a * .17) + lathe([(r * .15, a * .16), (r * .15, a * .52), (r * .11, a * .62), (0, a * .64)], 16, mat) + lathe([(0, -a * .75), (rim * r * .7, -a * .75), (rim * r * .7, -a * .15)], 24, "iron")
    return (t + h).rot("x", -90)


def torque_link(a, b, side, w=.05, mat="paint"):
    """scissors between two points of a leg, bulging out to `side`"""
    a, b, s = A(a, float), A(b, float), A(side, float)
    m = (a + b) / 2 + s
    out = []
    for p in (a, b):
        L = np.linalg.norm(m - p)
        q = plate([(0, -w / 2), (L, -w * .22), (L, w * .22), (0, w / 2)], w * .28, mat, holes=[[(L * .25, -w * .16), (L * .62, -w * .08), (L * .62, w * .08), (L * .25, w * .16)]], plane="xy", bevel=w * .05)
        out.append(q.aim(p, m, s))
    n = np.cross(s, b - a)
    n = n / np.linalg.norm(n) * w * .5
    return join(out) + tube([m - n, m + n], w * .14, 8, "forged") + tube([a - n * 1.3, a + n * 1.3], w * .14, 8, "forged") + tube([b - n * 1.3, b + n * 1.3], w * .14, 8, "forged")


def oleo(top, foot, r=.05, split=.6, link=(-.12, 0, 0), mat="paint", chrome="steel rough=.12 tarnish=.1 wear=0"):
    """shock-absorber leg: thick cylinder above, polished piston below, scissors bulging out to `link` (None = without)"""
    a, b = A(top, float), A(foot, float)
    L = np.linalg.norm(b - a)
    p = lathe([(0, 0), (r * .8, 0), (r, r * .3), (r, L * split - r * .8), (r * 1.18, L * split - r * .7), (r * 1.18, L * split - r * .1), (r * .8, L * split)], 20, mat, "x") + lathe([(r * .68, L * split * .9), (r * .68, L - r * .6)], 18, chrome, "x") + lathe([(r * .68, L - r * 1.6), (r * 1.0, L - r * 1.5), (r * 1.0, L), (0, L)], 18, mat, "x")
    p = p.aim(a, b, (1, 0, 0) if abs(b[2] - a[2]) > L * .5 else (0, 0, 1))
    if link is not None:
        d = (b - a) / L
        e = A(link, float) / np.linalg.norm(link) * r
        p = p + torque_link(a + d * (L * split - r * .5) + e, b - d * r * .9 + e, link, r * 1.1, mat)
    return p


# ---------------------------------------------------------------- cabin
def dial(name):
    """instrument faces: uv = place on the face (-1..1) + 4 x number of the dial"""
    n = mat.Net(name)
    x, y = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    i = n.math("FLOOR", n.math("DIVIDE", n.math("ADD", x, 2), 4))
    x = n.math("SUBTRACT", x, n.math("MULTIPLY", i, 4))
    r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x), n.math("MULTIPLY", y, y)))
    a = n.math("DIVIDE", n.math("ARCTAN2", y, x), 2 * math.pi)
    tick = lambda k, w: n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("MULTIPLY", n.math("ADD", a, 1), k)), .5)), w * k)
    band = lambda lo, hi: n.math("MULTIPLY", n.math("GREATER_THAN", r, lo), n.math("LESS_THAN", r, hi))
    m = n.math("MAXIMUM", n.math("MULTIPLY", tick(12, .012), band(.62, .86)), n.math("MULTIPLY", tick(60, .004), band(.76, .86)))
    t = n.math("MULTIPLY", n.math("FRACT", n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", i, 12.9898)), 43758.5)), 6.28)
    c, s = n.math("COSINE", t), n.math("SINE", t)
    u, v = n.math("ADD", n.math("MULTIPLY", x, c), n.math("MULTIPLY", y, s)), n.math("SUBTRACT", n.math("MULTIPLY", y, c), n.math("MULTIPLY", x, s))
    q = n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", v), n.math("MULTIPLY", n.math("SUBTRACT", .8, u), .07)), n.math("GREATER_THAN", u, -.18))
    m = n.math("MAXIMUM", m, n.math("MULTIPLY", q, n.math("LESS_THAN", u, .74)))
    col = n.mix(m, (.006, .006, .007), (.75, .74, .66))
    return n.finish(col, .25, 0, None, tint=False, Coat_Weight=1.0, Coat_Roughness=.03, Emission_Color=(.75, .74, .66, 1), Emission_Strength=n.math("MULTIPLY", m, .15))


mat.define("dial", dial)


def gauge(r=.038, i=0, mat="plain #16171a rough=.5"):
    """round instrument looking along +z"""
    p = lathe([(r * 1.22, 0), (r * 1.16, r * .24), (r * .98, r * .08)], 12, mat)
    t = ring(12, r * .98)
    f = Part(np.c_[t, np.full(12, r * .085)], [tuple(range(12))], uv=t / r + (4 * i, 0), mat="dial")
    return p + f


def dash(w=1.0, h=.42, cols=9, rows=4, hood=.22, mat="plain #1b1c1e rough=.7", seed=0, gap=(), r=.036, side=.0):
    """instrument panel looking backwards (-x), its lower edge at the origin, w wide, h high, with a glare hood `hood` metres deep. gap: columns left empty; side: how much the lower corners are cut in"""
    o = [(-w / 2 + side, 0), (w / 2 - side, 0), (w / 2, h * .45), (w / 2 - .02, h * .86), (w / 2 - .12, h), (-w / 2 + .12, h), (-w / 2 + .02, h * .86), (-w / 2, h * .45)]
    rg = np.random.default_rng(seed)
    g = []
    f = sd_poly(o)
    for i in range(rows):
        for j in range(cols):
            y, z = (.5 - (j + .5) / cols) * w * .93, (i + .5) / rows * h * .92
            q = r * rg.choice((1.0, 1.0, .82, .66))
            if j in gap or f(A(y), A(z)) > -q * 1.1:
                continue
            g.append(gauge(q, int(rg.integers(1, 400))).move(-y, z) if rg.random() > .12 else (tin(q * 1.8, q * 1.1, .012, "plain #23252a", .003) + join([cyl(.006, .02, 8, "plain #8d8d86").move(k * .018) for k in (-1, 0, 1)])).move(-y, z))
    g = join(g + [bolt((s * (w / 2 - .05), z, .004), r=.006, washer=False) for s in (-1, 1) for z in (h * .3, h * .7)]).xf(np.stack([V(0, -1, 0), V(0, 0, 1), V(-1, 0, 0)], 1)).move(-.014)
    p = plate(o, .025, mat, plane="yz", bevel=.006)
    a = np.linspace(0, 1, 17)
    top = np.stack([(w / 2 + .02) * np.sin((a * 2 - 1) * 1.25) / math.sin(1.25), h * .72 + (h * .34) * (1 - np.abs(a * 2 - 1) ** 3)], 1)
    H = np.stack([np.c_[np.full(17, .05), top], np.c_[np.full(17, -hood * .5), top * (1.03, 1) + (0, .012)], np.c_[-hood * (1 - .35 * np.abs(a * 2 - 1) ** 2), top * (1.05, 1) + (0, .004)]])
    return p + g + (grid(H, mat="leather #1c1c1c rough=.8").solid(.012, 0))


def console(l=.9, w=.34, h=.35, slope=.12, mat="plain #202225 rough=.65", seed=0):
    """pedestal between the pilots: its front at x = 0, going back to -l, with radio boxes on top"""
    p = plate([(0, 0), (0, h + slope), (-l * .3, h + slope), (-l, h), (-l, 0)], w, mat, bevel=.01)
    rg = np.random.default_rng(seed)
    x, out, n = -l * .32, [], V(-slope, 0, l * .7) / math.hypot(slope, l * .7)
    a = math.degrees(math.atan2(slope, l * .7))
    while x > -l + .07:
        d = rg.choice((.055, .075, .10))
        for s in (-1, 1):
            q = tin(d - .006, w * .47, .012, "plain #2b2d30 rough=.5", .002)
            for k in range(int(rg.integers(2, 5))):
                r = rg.choice((.006, .009, .013))
                q = q + cyl(r, .014 + r, 8, rg.choice(("plain #0f0f10", "plain #0f0f10", "plain #b9b6a8", "plain #8a2a20"))).move(rg.uniform(-d * .25, d * .25), (k + .7) / 5 * w * .42 - w * .19, .005)
            z = h + slope * (1 - (-x - l * .3) / (l * .7)) if x < -l * .3 else h + slope
            out.append(q.rot("y", -a).move(x - d / 2, s * w * .245, z - slope * d / 2 / (l * .7) + .006))
        x -= d
    return p + join(out)


def cyclic(h=.62, bend=.16, mat="paint #2a2c2a"):
    """control stick: foot at the origin, grip leaning towards the pilot (-x)"""
    P = path([(0, 0, 0), (.02, 0, h * .3), (-.02, 0, h * .6), (-bend, 0, h * .80), (-bend * 1.15, 0, h * .86)], 20)
    g = lathe([(.016, 0), (.021, .01), (.019, .03), (.022, .06), (.019, .09), (.024, .115), (.026, .135), (.018, .15), (0, .152)], 14, "plain #121212 rough=.5").rot("y", -8).move(P[-1])
    return tube(P, .014, 10, mat) + g + lathe([(.05, 0), (.045, .02), (.02, .10)], 14, "rubber") + cyl(.006, .012, 8, "plain #a02a20").move(P[-1] + (-.02, .008, .15))


def collective(l=.55, up=22, mat="paint #2a2c2a"):
    """lever at the pilot's left: pivot at the origin, pointing forward"""
    p = lathe([(.014, 0), (.014, l - .17), (.021, l - .165), (.021, l - .03), (.014, l - .02)], 12, mat, "x") + lathe([(.0215, l - .16), (.0225, l - .10), (.0215, l - .04)], 12, "rubber", "x") + tin(.07, .05, .045, "plain #1a1b1c", .006).move(l + .01)
    return (p + join([cyl(.005, .012, 8, "forged").move(l + .01 + .018 * k, 0, .022) for k in (-1, 0, 1)])).rot("y", -up) + tin(.09, .06, .07, mat, .01)


def pedals(w=.18, mat="alloy"):
    """rudder pedals for one pilot, feet at x = 0"""
    p = tin(.018, .085, .13, mat, .006).rot("y", 25) + join([box(.006, .075, .006, "rubber").rot("y", 25).move(-.012, 0, z) for z in (-.04, -.013, .013, .04)]) + tube([(.0, 0, -.05), (.06, 0, -.17)], .011, 8, mat) + tube([(.06, 0, -.17), (.16, 0, -.15)], .011, 8, mat)
    return p.move(0, w / 2) + p.move(.03, -w / 2)


def cushion(x, y, z, mat, puff=.012, seams=0):
    """soft pad, x by y, z thick, its underside at z = 0"""
    n, m = 13, 13
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, m), indexing="ij")
    e = (1 - np.abs(u) ** 6) * (1 - np.abs(v) ** 6)
    h = z * (.55 + .45 * e) + puff * (1 - u * u) * (1 - v * v) - (.4 * puff * np.abs(np.cos(v * seams * np.pi / 2)) ** 12 * e if seams else 0)
    U, W = u * x / 2 * (.96 + .04 * e), v * y / 2 * (.96 + .04 * e)
    top = np.stack([U, W, h], -1)
    p = grid(top, mat=mat, flip=True)
    b = np.concatenate([np.stack([u[0], v[0]], 1), np.stack([u[1:, -1], v[1:, -1]], 1), np.stack([u[-1, -2::-1], v[-1, -2::-1]], 1), np.stack([u[-2:0:-1, 0], v[-2:0:-1, 0]], 1)]) * (x / 2, y / 2)
    t = np.concatenate([top[0], top[1:, -1], top[-1, -2::-1], top[-2:0:-1, 0]])
    return right(join([p, grid(np.stack([np.c_[b, 0 * b[:, 0]], np.c_[b * 1.01, np.full(len(b), z * .3)], t]), wrap=True, mat=mat, flip=True), Part(np.c_[b, 0 * b[:, 0]], [tuple(range(len(b)))], mat=mat)]).weld(1e-4))


def belt(pts, w=.045, mat="canvas #6b6a4c", t=.003, up=None):
    """webbing strap along points"""
    P = path(pts, max(6, len(pts) * 4))
    return sweep(P, [(-w / 2, -t), (w / 2, -t), (w / 2, t), (-w / 2, t)], mat, up=up)


def seat(kind="pilot", w=.48, mat="canvas #57593f", frame="paint #4b4e3d", h=.34, back=.62, lean=12, belts=False):
    """seat with its hip point (see crew) at the origin, looking to +x; h: height of the hip point over the floor. kind: pilot (tubes and cushions), armour (with side shields, from 1965), bucket (sheet metal), sling (canvas on tubes); belts: loose harness (for empty seats)"""
    z = -.115
    b = rot("y", -lean)
    B = lambda p: p.xf(b).move(-.13, 0, z + .02)
    out = []
    if kind in ("pilot", "armour", "sling"):
        r = .013
        out += [tube(path([(-.02, y, .60 + back - .62), (0, y, .3), (0, y, 0)], 8), r, 8, frame).xf(b).move(-.13, 0, z + .02) for y in (-w / 2, w / 2)]
        out.append(B(tube(path([(-.02, -w / 2, back - .02), (-.024, -w * .36, back + .03), (-.024, w * .36, back + .03), (-.02, w / 2, back - .02)], 14), r, 8, frame)))
        out.append(tube(path([(-.14, -w / 2, z), (.28, -w / 2, z + .02), (.33, -w * .38, z + .02), (.33, w * .38, z + .02), (.28, w / 2, z + .02), (-.14, w / 2, z)], 26), r, 8, frame))
        for y in (-w * .42, w * .42):
            out += [tube([(.26, y, z), (.30, y, -h)], r, 8, frame), tube([(-.12, y, z), (-.16, y, -h)], r, 8, frame), tube([(.28, y, -h + .10), (-.12, y, z - .03)], r * .8, 8, frame), box(.62, .035, .02, "alloy", .004).move(.06, y, -h + .01)]
    if kind == "sling":
        out.append(cushion(.42, w * .97, .02, mat, -.02).move(.09, 0, z - .005))
        out += [B(belt([(.012, y, .05), (.02, y, .3), (.0, y, back - .02)], .05, mat)) for y in np.linspace(-w * .38, w * .38, 5)] + [B(belt([(.014, -w / 2, k), (.024, 0, k), (.014, w / 2, k)], .05, mat, up=(1, 0, 0))) for k in (.18, .36, .52)]
    elif kind == "bucket":
        o = [(-.16, .62), (-.13, .25), (-.10, .02), (-.04, -.04), (.30, 0), (.34, .02)]
        P = path([(x, 0, q) for x, q in o], 14)
        y = np.linspace(-1, 1, 11)
        S = np.stack([np.c_[P[:, 0] + .10 * abs(k) ** 4 * (P[:, 2] > .05), np.full(14, k * w / 2), P[:, 2] + .10 * abs(k) ** 4 * (P[:, 2] <= .05)] for k in y], 1)
        out.append(grid(S, mat=frame).solid(.008, 0).move(0, 0, z - .03))
        out.append(cushion(.38, w * .82, .05, mat, .015, 2).move(.10, 0, z - .03) + cushion(.42, w * .76, .045, mat, .012, 2).rot("y", 84).move(-.10, 0, z + .28))
        out += [tube([(x, y, z - .02), (x * 1.2, y, -h)], .014, 8, frame) for x in (-.05, .26) for y in (-w * .36, w * .36)]
    else:
        out.append(cushion(.44, w * .94, .075, mat, .015, 2).move(.09, 0, z - .012))
        out.append(B(cushion(.52, w * .90, .06, mat, .014, 2).rot("y", 90).move(-.005, 0, .33)))
    if kind == "armour":
        o = [(-.10, 0), (.20, 0), (.24, .12), (.12, .42), (.04, .62), (-.10, .62)]
        out += [B(plate(o, .018, frame, bevel=.004)).move(0, s * (w / 2 + .03)) for s in (-1, 1)] + [B(plate([(-w / 2, 0), (w / 2, 0), (w / 2, .60), (w * .4, .66), (-w * .4, .66), (-w / 2, .60)], .016, frame, plane="yz", bevel=.004)).move(-.05)]
    if belts:
        out += [B(belt([(-.03, s * .07, back + .03), (.03, s * .08, back - .10), (.045, s * .10, .30), (.07, s * .10, .10), (.20, s * .12, .085)], .042)) for s in (-1, 1)] + [belt([(-.10, s * w / 2, z), (.06, s * w * .42, z + .085), (.16, s * .05, z + .09)], .045) for s in (-1, 1)]
    return join(out)


def bench(w=1.2, mat="canvas #57593f", frame="alloy", h=.42, back=.45):
    """folding troop seat looking to +x: middle of the front edge at the origin (height h over the floor)"""
    r = .012
    out = [tube([(0, -w / 2, 0), (0, w / 2, 0)], r, 8, frame), tube([(-.38, -w / 2, .01), (-.38, w / 2, .01)], r, 8, frame), tube([(-.42, -w / 2, back), (-.42, w / 2, back)], r, 8, frame)]
    n = max(2, int(round(w / .55)))
    x = np.linspace(0, 1, 9)
    out.append(grid(np.stack([np.stack([-.38 * x, np.full(9, y), .012 - .035 * np.sin(np.pi * x)], 1) for y in np.linspace(-w / 2 + .01, w / 2 - .01, 2 + n)], 1), mat=mat).solid(.004, 0))
    for y in np.linspace(-w / 2 + .03, w / 2 - .03, n + 1):
        out += [tube([(0, y, 0), (-.03, y, -h)], r * .8, 8, frame), tube([(-.38, y, 0), (-.38, y, -h)], r * .8, 8, frame), tube([(-.38, y, 0), (-.42, y, back)], r * .8, 8, frame)]
    out += [belt([(-.385, y, .02), (-.405, y, back * .5), (-.415, y, back)], .05, mat, up=(1, 0, 0)) for y in np.linspace(-w / 2 + .08, w / 2 - .08, n * 4)]
    out += [belt([(-.395 - .012, -w / 2 + .02, back * k), (-.39 - .02 * k, w / 2 - .02, back * k)], .05, mat, up=(1, 0, 0)) for k in (.35, .7)]
    return join(out)


# ---------------------------------------------------------------- crew
def knee(a, c, l1, l2, pole):
    """middle joint of a limb from a to c, bending towards `pole`; -> (joint, end point within reach)"""
    a, c = A(a, float), A(c, float)
    d = c - a
    L = np.linalg.norm(d)
    d, L2 = d / L, min(L, (l1 + l2) * .995)
    x = (l1 * l1 - l2 * l2 + L2 * L2) / (2 * L2)
    p = A(pole, float) - d * (A(pole, float) @ d)
    return a + d * x + p / np.linalg.norm(p) * math.sqrt(max(l1 * l1 - x * x, 0)), a + d * L2


def fist(p, bar, back, side=1, mat="suede #55583f", r=.016, keep=.4):
    """hand closed round a bar at p (direction bar); back: direction from the bar to the back of the hand"""
    u = A(bar, float) / np.linalg.norm(bar)
    b = A(back, float) - u * (A(back, float) @ u)
    b = b / np.linalg.norm(b)
    f = np.cross(u, b) * side                                   # the way the fingers go round
    s = Sculpt()
    s.box(b * (r + .017) - f * .008, (.021, .040, .040), k=.01, R=np.stack([b, f, u], 1), round=.016)
    for k, h in enumerate((-.032, -.011, .010, .030)):
        q = [b * math.cos(t) * (r + .010) + f * math.sin(t) * (r + .010) + u * h for t in np.radians((35, 80, 125, 175, 215))]
        s.line(q, (.0115, .0115, .0105, .0098, .0088), k=.004)
    s.line([b * (r + .012) - f * .035 + u * .036, b * .012 - f * (r + .013) + u * .046, -b * (r + .008) - f * .006 + u * .036], (.013, .0125, .010), k=.008)
    return s.mesh(.0085, mat=mat).decimate(keep).move(p)


def cling(fn, pts, d=.004, n=None, it=6):
    """points pulled onto the surface of a distance function, d metres above it -> (points, outward directions)"""
    P = path(pts, n or len(pts) * 5)
    e = .004
    g = lambda P: np.stack([fn(P + np.eye(3)[i] * e) - fn(P - np.eye(3)[i] * e) for i in range(3)], 1) / (2 * e)
    for _ in range(it):
        q = g(P)
        P = P - q / np.maximum((q * q).sum(1, keepdims=True), .2) * (fn(P) - d)[:, None]
    q = g(P)
    return P, q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)


def strap(fn, pts, w=.045, mat="canvas #6b6a4c", d=.004, t=.0025, n=None):
    """webbing that follows a body"""
    P, N = cling(fn, pts, d, n)
    return sweep(P, [(-w / 2, -t * 2), (w / 2, -t * 2), (w / 2, t), (-w / 2, t)], mat, up=N)


def patch(R, az, el, c=(0, 0, 0), n=(17, 9), t=.2, mat="pane"):
    """piece of an ellipsoid shell: az, el: ranges in degrees (0, 0 = forward)"""
    a, e = np.meshgrid(np.radians(np.linspace(*az, n[0])), np.radians(np.linspace(*el, n[1])))
    P = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    p = grid(P * R + c, mat=mat)
    return p.solid(t, 1) if t else p


@functools.lru_cache(32)
def head_gear(kind="sph4", mat="paint #4a4d33 rough=.45", visor="down", face=None, skin="skin #b98463", detail=1.0):
    """head with helmet in cm round the ear canals, looking to +x. kind: sph4 (flying helmet with visor), aph5 (the same without cover), leather (Soviet, with goggles), headset (cap and earphones), bare; visor: down, up, dark"""
    from . import head as hd
    p = {**hd.FACE, **dict(face or ())}
    s = hd.head(p)
    lid = kind in ("sph4", "aph5", "leather")
    v = s.mesh(.7, (1.0 if lid else -11, -8.5, -12), (13, 8.5, 7.5 if lid else 14), skin, iso=0)
    c = v.centers()
    if lid:
        v = v.keep((c[:, 0] > 2.2) & (c[:, 2] < 7.2) & (c[:, 2] > -11.5) & (v.normals()[v.lv[v.fs[:-1]]] @ V(1, 0, 0) > -.85))
    v = v.decimate(min(1, .33 * detail))
    v.at["tint"], v.at["oil"] = hd.tints(v.v, p, shave=.35)
    out = [v]
    for y in (-1, 1):                                           # eyes
        b = ball(1.2, "eye #4a3420", 8).xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))
        d = b.v / 1.2
        b.at["er"], b.at["ev"] = np.arccos(np.clip(d[:, 0], -1, 1)), d + 3 * y
        out.append(b.move(p["eye_x"], y * p["eye_y"] * p["width"], p["eye_z"]))
    if kind in ("sph4", "aph5"):
        o = Sculpt(sym=True)
        o.ell((-1.0, 0, 5.0), (11.8, 10.1, 10.6), k=0).cap((-.6, 7.6, .2), (-.8, 7.6, -2.6), 4.3, 3.8, k=2.5, flat=((0, 1, 0), .72)).cap((-6, 0, -1), (-6, 6, -1), 4.0, 3.6, k=2.5)
        i = Sculpt(sym=True).ell((-1.0, 0, 4.6), (10.4, 8.8, 9.5), k=0).cap((-.4, 6.8, .2), (-.4, 6.8, -9), 3.4, 3.4, k=2)
        fn = lambda P: np.maximum(np.maximum(np.maximum(o(P), -i(P)), -(np.maximum(np.maximum(4.6 - P[:, 0], P[:, 2] - 6.4), np.abs(P[:, 1]) - 9.5))), -6.2 - P[:, 2] + .12 * P[:, 0])
        out.append(mesh_of(fn, .8, (-14, -12, -8), (12, 12, 17), mat, 2).decimate(.11 * detail))
        if kind == "sph4":
            out.append(patch(V(12.6, 10.9, 11.5), (-62, 62), (16, 62), (-1.0, 0, 5.0), (11, 4), -.9, mat))
            out.append(cyl(.7, .7, 10, "plain #1a1a1a").rot("y", 60).move(9.7, 0, 11.0))
        if visor:
            e = (-24, 18) if visor != "up" else (8, 44)
            out.append(patch(V(12.0, 10.4, 11.0), (-66, 66), e, (-.8, 0, 5.0), (13, 5), 0, "visor" if visor != "clear" else "pane"))
            out.append(tube(patch(V(12.05, 10.45, 11.05), (-66, 66), (e[0], e[0] + .1), (-.8, 0, 5.0), (13, 2), 0).v[:13], .16, 5, "plain #1c1c1c"))
        out.append(tube(path([(3.2, 9.9, -2.8), (8.5, 7.5, -5.6), (11.0, 3.0, -5.9), (11.5, 1.0, -5.7)], 9), .22, 5, "plain #141414") + ball(1.0, "plain #141414", 8, (.8, 1.5, .8)).move(11.5, .6, -5.7))
        out += [strap(lambda P: s(P) - .15, [(3.5, 7.2, -5), (5.5, 4, -9.2), (6, 0, -10.2), (5.5, -4, -9.2), (3.5, -7.2, -5)], 1.6, "canvas #44473a", .1, .1)]
    if kind == "leather":
        o = Sculpt(sym=True).ell((-1.1, 0, 5.0), (9.6, 8.1, 8.7), k=0).cap((-.4, 7.0, .6), (-.4, 7.4, -.6), 3.6, 3.4, k=1.0, flat=((0, 1, 0), .55)).ell((-4, 0, -1), (6.2, 6.8, 6.5), k=2).cap((0, 6.4, -2), (3.5, 4.8, -7.6), 2.2, 1.4, k=1.2)
        fn = lambda P: np.maximum(np.maximum(o(P), -(s(P) - .1)), -(np.maximum(np.maximum(4.4 - P[:, 0] + .05 * P[:, 2], P[:, 2] - 6.6), np.abs(P[:, 1]) - 7.2 + .25 * (P[:, 2] < 0) * -P[:, 2])))
        out.append(mesh_of(fn, .8, (-13, -12, -11), (11, 12, 15), mat if mat.startswith("leather") else "leather #2b2019", 2).decimate(.22 * detail))
        out += [lathe([(2.6, 0), (2.9, .3), (2.6, .9), (0, 1.1)], 16, "plain #17181a").rot("x", -90 * y).move(-.4, y * 9.1, .2) for y in (-1, 1)]
        g = Sculpt(sym=True).ell((8.6, 3.2, 10.0), (1.6, 3.2, 2.4), k=0).cap((9.3, 0, 10), (9.0, 1.5, 10), .8, .9, k=.6)
        out.append(g.mesh(.55, mat="rubber #1d1b19") + join([ball(2.2, "visor", 14, (.35, 1.05, .8)).rot("z", 10 * y).move(9.9, 3.2 * y, 10.1) for y in (-1, 1)]))
        out.append(strap(o, [(6.5, 6, 9.8), (-2, 8.3, 9.3), (-9.5, 3, 8.2), (-9.5, -3, 8.2), (-2, -8.3, 9.3), (6.5, -6, 9.8)], 2.2, "canvas #34322a", .15, .1))
    if kind == "headset":
        o = Sculpt(sym=True).ell((-1.2, 0, 5.2), (9.5, 8.0, 8.6), k=0)
        fn = lambda P: np.maximum(np.maximum(o(P), -(s(P) - .05)), 5.2 - P[:, 2] - .10 * P[:, 0])
        out.append(mesh_of(fn, .8, (-12, -10, 2), (10, 10, 15), mat, 2).decimate(.25 * detail))
        out.append(patch(V(16.0, 9.0, 4.0), (-46, 46), (4, 34), (-1.0, 0, 4.0), (13, 4), .3, mat))
        out.append(tube(path([(-.5, 8.6, 1), (-.5, 9.3, 7), (-.5, 5, 13.6), (-.5, -5, 13.6), (-.5, -9.3, 7), (-.5, -8.6, 1)], 22), .4, 6, "forged"))
        out += [lathe([(3.3, 0), (3.6, .8), (3.3, 2.0), (1.5, 2.6), (0, 2.6)], 16, "plain #161616").rot("x", -90 * y).move(-.4, y * 7.4, .3) for y in (-1, 1)]
        out.append(tube(path([(1.5, 9.4, -1.5), (8, 7, -5), (11.2, 1.5, -5.6)], 10), .2, 6, "plain #141414") + ball(.9, "plain #141414", 10).move(11.3, 1.0, -5.6))
    return join(out)


mat.define("visor", lambda n: pane(n, "#4b5a46", .80, .03, .06, .8))
POSES = dict(
    pilot=dict(lean=12, knees=((.43, .13, .10), (.43, -.13, .10)), feet=((.66, .10, -.26), (.69, -.10, -.25)), toes=35, hands=((.24, .30, .06), (.36, .0, .19)), bars=((1, 0, .4), (-.15, 0, 1)), backs=((0, .5, 1), (-1, -.9, 0))),
    sit=dict(lean=4, knees=((.42, .12, .03), (.42, -.12, .03)), feet=((.46, .13, -.37), (.47, -.13, -.37)), toes=0, hands=((.36, .13, .12), (.36, -.12, .12)), bars=((0, 1, 0), (0, 1, 0)), backs=((.3, 0, 1), (.3, 0, 1))),
    gun=dict(lean=-6, knees=((.40, .17, .04), (.40, -.17, .04)), feet=((.42, .18, -.36), (.38, -.18, -.36)), toes=0, hands=((.42, .06, .36), (.42, -.06, .36)), bars=((0, 0, 1), (0, 0, 1)), backs=((-1, .5, 0), (-1, -.5, 0))),
    stand=dict(lean=-4, knees=((.05, .12, -.42), (.12, -.12, -.40)), feet=((-.05, .13, -.82), (.10, -.13, -.82)), toes=0, hands=((.42, .06, .32), (.42, -.06, .32)), bars=((0, 0, 1), (0, 0, 1)), backs=((-1, .5, 0), (-1, -.5, 0))))


def crew(pose="pilot", suit="cotton #5d5e42 dirt=.2", helmet="sph4", helmet_mat="paint #4a4d33 rough=.45", visor="down", vest="plate", vest_mat="canvas #4d5038", gloves="suede #585b41", boots="leather #1d1b19 rough=.45", skin="skin #b98463",
         face=None, turn=0, nod=0, harness=True, seed=0, detail=1.0, **over):
    """one man, 1.78 m, hip joint at the origin, looking to +x. pose: pilot, sit, gun (hands on spade grips), stand, or give knees, feet, hands (left, right), bars (what the hands hold), backs, lean, toes yourself;
    helmet, visor: see head_gear; vest: plate (armour), survival (pockets), life (yellow life vest), None; turn, nod: head in degrees; detail: finer or coarser mesh"""
    o = {**POSES[pose], **over}
    B = rot("y", -o["lean"])
    T = lambda *p: B @ V(*p)
    s, b = Sculpt(), Sculpt()
    sh = [T(-.01, .185, .495), T(-.01, -.185, .495)]
    hp = [V(.0, .092, 0), V(.0, -.092, 0)]
    b.ell(T(0, 0, .03), (.130, .176, .125), k=.03, R=B).ell(T(.01, 0, .175), (.135, .166, .125), k=.03, R=B).ell(T(.0, 0, .36), (.130, .174, .20), k=.07, R=B)
    for y in (1, -1):
        b.cap(T(-.01, .05 * y, .535), T(-.01, .185 * y, .497), .062, .066, k=.05)
    b.cap(T(-.01, 0, .50), T(.01, 0, .58), .078, .072, k=.04)
    s.ops, s.lo, s.hi = list(b.ops), b.lo, b.hi
    limbs, out = [], []                                         # limbs: (from, to, inner side, radius, places where cloth gathers, height of the folds)
    for i, y in enumerate((1, -1)):
        pole = V(-.25, .55 * y, -1) if pose != "gun" else V(-.2, 1.0 * y, -.75)
        w = A(o["hands"][i], float)
        bk = A(o["backs"][i], float) / np.linalg.norm(o["backs"][i])
        wr = w + bk * .035 - (w - sh[i]) / np.linalg.norm(w - sh[i]) * .075
        el, wr = knee(sh[i], wr, .285, .255, pole)
        s.cap(sh[i], el, .069, .057, k=.03).cap(el, wr, .057, .048, k=.015).cap(wr + (el - wr) * .06, wr + (el - wr) * .015, .053, .051, k=.004)
        kn, an = knee(hp[i], o["feet"][i], .43, .42, A(o["knees"][i], float) - (hp[i] + A(o["feet"][i], float)) / 2)
        s.cap(hp[i] + (.01, 0, .0), kn, .098, .078, k=.04).cap(kn, an + (kn - an) * .42, .077, .074, k=.02).cap(an + (kn - an) * .42, an + (kn - an) * .26, .074, .058, k=.02)
        ie, ik = sh[i] + wr - 2 * el, hp[i] + an - 2 * kn       # towards the inside of the bend
        limbs += [(sh[i], el, ie, .066, ((.02, .3), (.92, .38)), .018), (el, wr, ie, .055, ((.08, .34), (.95, .26)), .016), (hp[i], kn, ik, .088, ((.08, .34), (.98, .32)), .021), (kn, an, ik, .070, ((.04, .28), (.62, .24)), .019)]
        m, d = (hp[i] * .35 + kn * .65), (kn - hp[i]) / np.linalg.norm(kn - hp[i])      # leg pocket with its flap
        f = frame(d, (0, .35 * y, 1))
        for u, l, h in ((0, .080, .010), (-.062, .022, .015)):
            s.box(m + d * u + f[:, 2] * .076, (l, .058, h), k=.004, R=f, round=.006)
        out.append(fist(w, o["bars"][i], bk, -y, gloves, keep=.26 * detail))
        sn = (kn - an) / np.linalg.norm(kn - an)                # boot
        t = math.radians(o["toes"])
        fd = V(math.cos(t), .12 * y, math.sin(t))
        fd = fd / np.linalg.norm(fd)
        fu = np.cross(fd, np.cross(V(0, 0, 1), fd))
        fu = fu / np.linalg.norm(fu)
        q = Sculpt().cap(an + sn * .11, an - sn * .02, .053, .047, k=.01).cap(an - fu * .035 - fd * .035, an - fu * .045 + fd * .06, .043, .043, k=.03).cap(an - fu * .02 + fd * .02, an - fu * .05 + fd * .14, .040, .036, k=.03).cap(an - fu * .055 + fd * .10, an - fu * .057 + fd * .165, .044, .034, k=.02)
        q.cut("box", an - fu * .13, (.4, .4, .05), k=0, R=np.stack([fd, np.cross(fu, fd), fu], 1))
        out.append(q.mesh(.017, mat=boots).decimate(.20 * detail))
        sole = [(-.080, 0), (-.070, .032), (0, .034), (.08, .043), (.15, .040), (.195, .018), (.20, 0), (.195, -.018), (.15, -.040), (.08, -.043), (0, -.034), (-.070, -.032)]
        fr = np.eye(4)
        fr[:3, :3], fr[:3, 3] = np.stack([fd, np.cross(fu, fd), fu], 1), an - fu * .088
        out.append(plate(sole, .022, "rubber #1a1918", plane="xy").xf(fr))
    rg = np.random.default_rng(seed)
    ph = rg.uniform(0, 6, len(limbs))

    def folds(P):
        q = noise(P, .16, seed, 2)
        h = .016 * (q - .5)
        for (a, c, inner, r, places, amp), p0 in zip(limbs, ph):
            L = np.linalg.norm(c - a)
            d = (c - a) / L
            e = P - a
            t = e @ d
            m = np.nonzero((t > -.06) & (t < L + .06))[0]
            e, t = e[m], t[m]
            e = e - t[:, None] * d
            l = np.linalg.norm(e, axis=1)
            k = l < r * 1.9
            m, e, t, l = m[k], e[k], t[k], l[k]
            u = inner - d * (inner @ d)
            u = u / max(np.linalg.norm(u), 1e-6)
            c1, c2 = e @ u / np.maximum(l, 1e-6), e @ np.cross(d, u) / np.maximum(l, 1e-6)      # c1 = 1 on the inside of the bend
            for z, wd in places:
                g = np.exp(-((t - z * L) / (wd * L)) ** 2) * (.62 + .38 * c1)
                w = (t - z * L) / .056 * np.pi * (1.0 - .28 * c1) + 1.5 * c2 + 5 * (q[m] - .5) + p0
                h[m] += amp * g * (np.abs(np.sin(w)) ** .8 - .72)
        e = P @ B                                               # shirt gathered over the belt
        g = np.exp(-((e[:, 2] - .11) / .07) ** 2) * (np.linalg.norm(e[:, :2], axis=1) < .24)
        return h + .014 * g * (np.abs(np.sin(8 * np.arctan2(e[:, 1], e[:, 0]) + 7 * (q - .5))) - .7)
    s.bump(folds)
    c = s.mesh(.0145, mat=suit)
    c = c.decimate(min(1, 3800 * detail / max((np.diff(c.fs) - 2).sum(), 1)))
    h = folds(c.v)
    c.at["tint"] = np.repeat(np.clip(h * np.where(h < 0, 34, 9), -.42, .12)[:, None], 3, 1)
    out.append(c)
    out.append(strap(b, [T(.13, 0, .08), T(.06, .16, .08), T(-.10, .12, .08), T(-.13, 0, .08), T(-.10, -.12, .08), T(.06, -.16, .08), T(.13, 0, .08)], .05, "canvas #3f4231", .008, n=18) + tin(.012, .06, .05, "forged", .004).xf(B).move(T(.150, 0, .085)))
    body = b
    if vest:
        vm = "canvas #b98a25" if vest == "life" else vest_mat
        box_ = lambda P, c, h, r: (lambda q: np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r)(np.abs(P @ B - c) - A(h) + r)
        lay = .036 if vest == "plate" else .024
        zone = (lambda P: np.maximum(box_(P, V(0, 0, .36), (.3, .21, .20), .05), .055 - np.abs(P[:, 1]))) if vest == "life" else lambda P: np.minimum(box_(P, V(.12, 0, .30), (.16, .165, .20), .05), box_(P, V(-.12, 0, .30), (.13, .165, .21), .05))
        fn = lambda P: np.maximum(np.maximum(b(P) - lay, .004 - b(P)), zone(P))
        c = mesh_of(fn, .018, T(0, 0, .3) - (.26, .27, .30), T(0, 0, .3) + (.28, .27, .32), vm, 2)
        out.append(c.decimate(min(1, (1400 if vest == "life" else 850) * detail / max((np.diff(c.fs) - 2).sum(), 1))))
        body = lambda P: b(P) - lay
        if vest != "life":
            for y, z, w, h in ((.075, .22, .09, .10), (-.075, .22, .09, .10), (.075, .36, .08, .085)) if vest == "survival" else ((.0, .20, .20, .11),):
                P, N = cling(body, [T(.2, y, z), T(.2, y, z + .01)], .0, 2)
                fr = np.eye(4)
                fr[:3, :3], fr[:3, 3] = np.stack([np.cross(T(0, 0, 1), N[0]), np.cross(N[0], np.cross(T(0, 0, 1), N[0])), N[0]], 1), P[0]
                out.append((tin(w, h, .034, vm, .010) + tin(w * 1.03, h * .4, .040, vm, .008).move(0, h * .32)).xf(fr))
        for y in (1, -1):
            out.append(strap(body if vest != "life" else b, [T(.12, .10 * y, .42), T(.06, .11 * y, .56), T(-.06, .10 * y, .55), T(-.13, .08 * y, .40)], .05, vm, .004, n=12))
    if harness:
        for y in (1, -1):
            out.append(strap(body, [T(-.20, .06 * y, .52), T(-.02, .085 * y, .62), T(.13, .085 * y, .45), T(.17, .06 * y, .28), T(.16, .015 * y, .12)], .044, "canvas #77765c", .006, n=16))
        out.append(strap(body, [T(-.02, .19, -.02), T(.10, .13, .06), T(.15, 0, .10), T(.10, -.13, .06), T(-.02, -.19, -.02)], .05, "canvas #77765c", .010, n=14) + cyl(.028, .016, 12, "forged", "x", .004).xf(B).move(T(.175, 0, .11)))
    hd = head_gear(helmet, helmet_mat, visor, tuple(sorted(face.items())) if face else None, skin, detail).scale(.01).rot("y", nod).rot("z", turn).xf(rot("y", -o["lean"] * .3)).move(T(.02, 0, .695))
    fr = np.eye(4)
    fr[:3, :3], fr[:3, 3] = B @ rot("y", 12), T(.0, 0, .572)
    out.append(collar(fr, suit))
    return join(out + [hd, tube([T(-.01, 0, .54), T(.012, 0, .66)], .058, 12, skin)])


def collar(m, mat, r=.068, w=.042, n=13):
    """turned-down shirt collar, open in front; m: 4x4 matrix of the foot of the neck"""
    a = np.radians(np.linspace(24, 336, n))
    e = np.cos(a / 2) ** 2                                      # 1 at the ends in front
    q = [(r, 0), (r * 1.08, .038), (r * 1.20, .040), (r * 1.42 + .010, .040 - w)]
    return grid(np.stack([np.stack([k * np.cos(a) * 1.05 + (.012 * e if i > 1 else 0), k * np.sin(a), z - .012 * e * (i == 3) - .010 * e], 1) for i, (k, z) in enumerate(q)]), mat=mat).solid(.004, 0).xf(m)


# ---------------------------------------------------------------- weapons: looking to +x, the pivot at the origin
GUNS = dict(  # barrel length and radius, receiver length, width, height, style of the barrel, muzzle, rear end
    m60=dict(l=.56, r=.011, box=(.36, .065, .10), style="gas", muzzle="slits", rear="spade", sight=.10),
    mag=dict(l=.63, r=.012, box=(.36, .07, .11), style="gas", muzzle="cone", rear="spade", sight=.08),
    aa52=dict(l=.60, r=.013, box=(.32, .06, .09), style="ribs", muzzle="cone", rear="stock", sight=.08),
    m2=dict(l=1.14, r=.022, box=(.55, .10, .15), style="sleeve", muzzle="plain", rear="spade", sight=.12),
    m1919=dict(l=.60, r=.024, box=(.34, .07, .15), style="holes", muzzle="plain", rear="spade", sight=.09),
    a127=dict(l=1.0, r=.019, box=(.60, .09, .14), style="gas", muzzle="cone", rear="spade", sight=.14),
    sg43=dict(l=.72, r=.018, box=(.38, .075, .11), style="ribs", muzzle="cone", rear="spade", sight=.09),
    mg151=dict(l=1.05, r=.022, box=(.70, .13, .19), style="plain", muzzle="cone", rear="none", sight=.10))


def gun(kind="m60", mat="gunmetal rough=.5 wear=.5", grip="plain #17181a rough=.6", can="paint #4b5034 wear=.5", belted=True, collector=False, **kw):
    """machine gun; kinds: see GUNS (or give the dimensions yourself). can: ammunition box on the left (None = without), belted: cartridge belt, collector: bag for empty cases"""
    g = {**GUNS[kind], **kw}
    L, r, (bl, bw, bh) = g["l"], g["r"], g["box"]
    x0, x1 = -bl * .62, bl * .38                                # receiver from x0 to x1
    p = tin(bl, bw, bh, mat, .006).move((x0 + x1) / 2) + tin(bl * .50, bw * .92, bh * .22, mat, .006).move(x0 + bl * .55, 0, bh * .58) + tin(bl * .16, bw * .7, bh * .20, mat, .004).move(x0 + bl * .12, 0, bh * .52)
    p = p + join([bolt((x0 + bl * k, s * bw / 2, bh * z), (0, s, 0), .005, washer=False) for s in (-1, 1) for k, z in ((.08, .25), (.08, -.25), (.5, -.3), (.9, .2), (.9, -.2))])
    e = x1 + L
    if g["style"] in ("sleeve", "holes"):
        R, q = r * 1.75, x1 + L * (.32 if g["style"] == "sleeve" else .86)
        p = p + lathe([(r, e), (r, x1)][::-1], 12, mat, "x") + lathe([(R * .6, x1 - .01), (R, x1), (R, q - .01), (R * .7, q)], 16, mat, "x")
        n = int((q - x1) / (R * 1.9))
        for k in range(n):
            p = p + star(cyl(R * .30, .002, 8, "plain #050505").rot("y", 90).move(R + .0005), 6, 30 * (k % 2)).rot("y", 90).move(x1 + (k + .7) * (q - x1) / n)
    else:
        rings = []
        if g["style"] == "ribs":
            for x in np.arange(x1 + .03, x1 + L * .85, .022):
                rings += [(r, x), (r * 1.55, x + .003), (r * 1.55, x + .009), (r, x + .012)]
        p = p + lathe([(r * 1.7, x1 - .01), (r * 1.7, x1 + .05), (r * 1.15, x1 + .06)] + rings + [(r, x1 + L * .9), (r, e)], 12, mat, "x")
        if g["style"] == "gas":
            y = -r * 3.1
            p = p + tube([(x1 - .02, 0, y), (x1 + L * .62, 0, y)], r * .95, 10, mat) + tin(.05, r * 2.6, r * 5.2, mat, .004).move(x1 + L * .62, 0, y / 2) + tin(L * .34, bw * .72, bh * .34, grip, .008).move(x1 + L * .20, 0, y - .012)
            for s in (-1, 1):
                p = p + tube([(x1 + L * .70, s * .016, y * .9), (x1 + L * .28, s * .024, y * 1.5)], .0065, 6, mat)            # folded bipod
    m = dict(slits=[(r * 1.0, e - .005), (r * 1.7, e + .01), (r * 1.7, e + .07), (r * 1.1, e + .075)], cone=[(r * .9, e - .02), (r * 1.2, e), (r * 2.0, e + .07), (r * 1.7, e + .07), (r * .7, e + .02)], plain=[(r, e - .01), (r * 1.25, e), (r * 1.25, e + .03), (r * .6, e + .03)])[g["muzzle"]]
    p = p + lathe(m, 14, mat, "x") + lathe([(0, e + .02), (r * .75, e + .025)], 10, "plain #040404", "x")
    if g["muzzle"] == "slits":
        p = p + join([box(.045, .004, .001, "plain #040404").move(0, 0, r * 1.7).rot("x", a).move(e + .04) for a in range(0, 360, 72)])
    # sights and handle
    h = g["sight"]
    p = p + tube(np.stack([0 * np.arange(12), .022 * np.cos(np.arange(12) * np.pi / 6), h + .022 * np.sin(np.arange(12) * np.pi / 6)], 1) + (x1 + L * .55, 0, 0), .002, 5, mat, closed=True) + tube([(x1 + L * .55, 0, r), (x1 + L * .55, 0, h + .005)], .0025, 6, mat) + tin(.012, .03, h * .55, mat, .003).move(x0 + bl * .3, 0, bh * .6 + h * .2)
    if g["rear"] == "spade":
        for s in (-1, 1):
            y = s * max(.055, bw * .6)
            p = p + tube(path([(x0, s * bw * .3, -.02), (x0 - .06, y, -.05), (x0 - .10, y, -.05)], 6), .007, 6, mat) + lathe([(.010, -.055), (.016, -.05), (.0175, 0), (.016, .06), (.010, .065)], 12, grip).move(x0 - .10, y) + tube([(x0, s * bw * .3, .04), (x0 - .10, y, .055)], .006, 6, mat)
        p = p + tin(.012, .05, .03, mat, .004).move(x0 - .075, 0, .01) + cyl(.03, .03, 14, mat, "x", .006).move(x0 - .03)
    elif g["rear"] == "stock":
        p = p + plate([(x0 + .01, .03), (x0 - .30, .015), (x0 - .31, -.10), (x0 - .27, -.10), (x0 - .10, -.035), (x0 + .01, -.03)], .04, grip, bevel=.008) + plate([(x0 + .10, -.04), (x0 + .14, -.04), (x0 + .10, -.15), (x0 + .06, -.15)], .032, grip, bevel=.006)
    if can:
        c = (.28, .10, .19) if g["r"] < .018 else (.32, .16, .22)
        q = V(x0 + bl * .55, bw / 2 + c[1] * .75, -bh * .35 - c[2] * .28)
        p = p + tin(*c, can, .008).move(q) + tin(c[0] * 1.02, c[1] * 1.03, .02, can, .004).move(q + (0, 0, c[2] * .43)) + tin(.02, .012, .07, "forged", .002).move(q + (c[0] / 2, 0, c[2] * .3)) + tin(c[0] * .5, bw * .4 + .03, .012, mat, .003).move(q[0], bw / 2 + .02, q[2] - c[2] * .3)
        if belted:
            p = p + cartridges([(q[0], q[1], q[2] + c[2] * .3), (q[0], q[1] - .005, q[2] + c[2] * .62), (q[0], bw * .62, bh * .42), (q[0], bw * .3, bh * .36)], .052 if g["r"] < .018 else .10)
    if collector:
        p = p + Sculpt().ell((0, 0, 0), (.06, .05, .10), k=0).box((0, 0, .08), (.05, .035, .04), k=.03).mesh(.018, mat="canvas #5a5c41").move(x0 + bl * .6, -bw / 2 - .05, -.08)
    return p


def cartridges(pts, l=.052, r=None, gap=1.12):
    """belt of cartridges hanging along points, the rounds along x"""
    r = r or l * .085
    P = path(pts, 60)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = int(s[-1] / (2 * r * gap))
    c = lathe([(0, 0), (r, 0), (r, l * .66), (r * .62, l * .74)], 7, "brass rough=.4", "x") + lathe([(r * .60, l * .74), (r * .55, l * .86), (0, l)], 6, "copper", "x")
    k = lathe([(r * 1.12, l * .25), (r * 1.12, l * .45)], 7, "park", "x")
    return join([(c + k).move(*[np.interp((i + .5) / n * s[-1], s, P[:, j]) for j in range(3)]) for i in range(n)]).move(-l / 2)


def minigun(mat="gunmetal rough=.45 wear=.5", l=.56):
    """six-barrelled M134 -> (barrels turning round the x axis, body). For the bones MinigunL / MinigunR"""
    b = lathe([(0, 0), (.0095, 0), (.0095, l), (.0062, l), (.0062, l - .03)], 9, mat, "x")
    q = join([b.move(0, .032 * math.cos(a), .032 * math.sin(a)) for a in np.arange(6) * np.pi / 3])
    for x, r in ((.02, .052), (l * .45, .047), (l * .93, .046)):
        q = q + cyl(r, .018, 20, mat, "x", .003).move(x)
    s = cyl(.055, .20, 20, mat, "x", .008).move(-.20) + cyl(.045, .14, 18, "paint #3a3c34", "x", .01).move(-.32, 0, .075) + tin(.16, .12, .09, mat, .01).move(-.13, .06) + cyl(.03, .10, 14, "plain #17181a", "x", .005).move(-.30)
    return q, s


def pod(n=7, l=1.5, d=.25, tube_d=.076, mat="paint #4c5038 wear=.45", nose="flat", rockets=True, tip="paint #3b3f34", tail="open"):
    """rocket launcher along +x, its middle at the origin: 7, 19 (American 70 mm), 16 (Soviet 57 mm, tube_d=.062, nose=cone), 18 and 36 (French), or a list of (y, z)"""
    ring_ = lambda k, r, a=0: [(r * math.cos(a + 2 * math.pi * i / k), r * math.sin(a + 2 * math.pi * i / k)) for i in range(k)]
    u = tube_d * 1.06
    P = n if not isinstance(n, int) else {7: [(0, 0)] + ring_(6, u), 19: [(0, 0)] + ring_(6, u) + ring_(12, u * 1.96, math.pi / 12), 16: ring_(5, u * .88) + ring_(11, u * 1.95), 18: ring_(6, u) + ring_(12, u * 1.96), 36: ring_(6, u) + ring_(12, u * 1.96) + ring_(18, u * 2.95)}.get(n) or ring_(n, d * .34)
    R, x = d / 2, l / 2
    f = .02 if nose == "flat" else .35 * d
    body_ = lathe([(R * .90, -x), (R, -x + .02), (R, x - f - .03), (R * 1.0, x - f)] + ([(R * .97, x - .004), (R * .93, x)] if nose == "flat" else [(R * .95, x - f * .55), (R * .84, x - f * .2), (R * .72, x)]), 32, mat, "x")
    body_ = body_ + join([lathe([(R * 1.0, q - .012), (R * 1.02, q - .010), (R * 1.02, q + .010), (R, q + .012)], 32, mat, "x") for q in (-x * .55, 0, x * .55)])
    face = R * (.93 if nose == "flat" else .72)
    holes = [ring(8, tube_d * .47) + p for p in P if math.hypot(*p) + tube_d * .47 < face or nose != "flat"]
    fp = plate(ring(32, R * .94), .008, mat, holes, plane="yz")
    a = [fp.move(x - (.012 if nose == "flat" else f * .9)), fp.move(-x + .03)]
    for y, z in P:
        a.append(lathe([(tube_d * .47, x - .012), (tube_d * .47, -x + .03)], 8, "iron", "x").move(0, y, z))
        if rockets:
            a.append(lathe([(tube_d * .44, x - .22), (tube_d * .44, x - .10), (tube_d * .30, x - .045), (0, x - .012)], 7, tip, "x").move(0, y, z))
        a.append(lathe([(0, -x + .10), (tube_d * .30, -x + .10), (tube_d * .36, -x + .05)], 7, "iron", "x").move(0, y, z))
    lug = join([tin(.05, .03, .04, "forged", .005).move(q, 0, R + .012) for q in (-.178, .178)])
    return body_ + join(a) + lug


def missile(l=1.2, d=.165, span=.5, fins=4, sweep_=.35, mat="paint #4d5138", nose="ogive", nose_mat=None, root=(.28, .78), k=1.0, a0=45):
    """guided missile along +x, its middle at the origin. root: where the wings begin and end, measured from the tail / length (SS.11: l 1.2, d .165, span .5; TOW, HOT: use tube launchers with pod(...))"""
    r, x = d / 2, l / 2
    q = dict(ogive=[(r, x - d * 1.7), (r * .86, x - d * 1.0), (r * .55, x - d * .4), (r * .2, x - d * .08), (0, x)], cone=[(r, x - d * 1.6), (r * .12, x - .01), (0, x)], round=[(r, x - d * .5), (r * .7, x - d * .14), (0, x)])[nose]
    p = lathe([(r * .55, -x), (r * .6, -x + .01), (r * .96, -x + .02), (r, -x + .05)] + q[:1], 20, mat, "x") + lathe(q, 20, nose_mat or mat, "x") + lathe([(0, -x + .03), (r * .5, -x + .03), (r * .55, -x)], 14, "iron", "x") + lathe([(r * 1.02, x - d * 1.75), (r * 1.02, x - d * 1.62)], 20, "forged", "x")
    a, b = -x + l * root[0] - l * .2, -x + l * root[1] - l * .2
    f = fin([((b, 0, r * .7), (a, 0, r * .7), .022 * k), ((b - (b - a) * sweep_ - .02, 0, span / 2), (a, 0, span / 2), .010 * k)], res=.05, tip=False, paint=mat, step=.12)
    f = join([q for q, _ in f.parts()])
    f.at.pop("nrm", None)
    return p + join([f.rot("x", a0 + 360 * i / fins) for i in range(fins)])


# ---------------------------------------------------------------- fittings
def whip(h=1.6, r=.006, lean=(-.25, 0), mat="plain #26272a", base="plain #d8d4c8"):
    """rod antenna on the xy plane, bent back by the wind"""
    t = np.linspace(0, 1, 9)
    return tube(np.stack([lean[0] * h * t ** 2, lean[1] * h * t ** 2, .03 + h * t], 1), r * (1 - .6 * t), 6, mat) + lathe([(.035, 0), (.035, .008), (.02, .014), (.016, .05), (r, .07)], 12, base) + bolts(.027, 4, .004, .008)


def blade_antenna(h=.28, c=.16, mat="paint #2f322a", sweep_=.35):
    """flat antenna on the xy plane"""
    p = fin([((c * .5, 0, 0), (-c * .5, 0, 0), .022), ((c * .5 - h * sweep_, 0, h), (-c * .35 - h * sweep_, 0, h), .012)], res=.04, paint=mat, step=.06)
    p = join([q for q, _ in p.parts()])
    p.at.pop("nrm", None)
    return p + plate(ring(16, c * .62, ry=.035), .008, mat, plane="xy", bevel=.003).move(0, 0, .003)


def lamp(r=.09, mat="paint #3b3d30", depth=.07, tilt=0, lit=.6):
    """landing light looking along +x"""
    p = lathe([(r * .4, -depth * 1.3), (r * .8, -depth), (r, -depth * .4), (r * 1.06, 0), (r * 1.02, .012), (r * .94, .010)], 20, mat, "x") + lathe([(0, -depth * .7), (r * .5, -depth * .55), (r * .94, 0)], 20, "steel rough=.08 tarnish=.05 wear=0", "x") + lathe([(r * .94, .004), (r * .5, .014), (0, .017)], 20, "pane", "x") + ball(r * .16, "light #fff2d8 emit=%.2f" % lit, 8).move(-depth * .3)
    return p.rot("y", tilt)


def nav_light(color="#c02018", r=.028, l=.07, mat="paint #3b3d30"):
    """position light, a drop looking along +x with its foot on the xy plane"""
    return tin(l * 1.5, r * 1.6, .012, mat, .003).move(0, 0, .006) + ball(1.0, "glow " + color, 12, (l * .55, r * .8, r)).move(l * .1, 0, .014 + r * .7) + ball(1.0, mat, 10, (l * .45, r * .85, r * 1.03)).move(-l * .32, 0, .014 + r * .7)


def beacon(color="#c02018", r=.055, h=.10, mat="paint #3b3d30"):
    """turning red light on the xy plane"""
    return lathe([(r * 1.25, 0), (r * 1.25, .012), (r * 1.05, .022), (r * 1.05, .035)], 18, mat) + lathe([(r, .035), (r * 1.0, h * .65), (r * .7, h * .92), (0, h)], 18, "glow " + color) + tin(r * .5, r * 1.1, h * .5, "forged", .004).move(0, 0, h * .45)


def glow(name):
    """coloured lamp glass"""
    c = mat.rgb(name.split()[-1])
    return mat.plain(name, c, rough=.12, coat=1.0, var=.05, bumpy=0, emit=.25)


for _c in ("#c02018", "#1f8a3a", "#e8e4d4", "#d07818"):
    mat.define("glow " + _c, glow)


def pitot(l=.42, r=.011, mat="forged"):
    """air speed tube looking along +x, foot on the xy plane"""
    return tube(path([(0, 0, 0), (.02, 0, .07), (.09, 0, .10), (.16, 0, .10)], 10), r * 1.25, 8, "paint #3b3d30") + lathe([(r, .15), (r, l), (r * .7, l + .015), (r * .35, l + .005)], 10, mat, "x").move(0, 0, .10) + cyl(.03, .008, 12, "paint #3b3d30")


def handle(w=.12, h=.035, r=.007, mat="forged"):
    """grab handle along x on the xy plane"""
    return tube(path([(-w / 2, 0, 0), (-w / 2, 0, h * .8), (-w * .38, 0, h), (w * .38, 0, h), (w / 2, 0, h * .8), (w / 2, 0, 0)], 16), r, 7, mat) + cyl(r * 2, .005, 10, mat).move(-w / 2) + cyl(r * 2, .005, 10, mat).move(w / 2)


def latch(l=.13, mat="alloy"):
    """door handle in its oval plate, on the xy plane"""
    return plate(ring(18, l * .62, ry=l * .26, k=2.6), .006, "paint #2c2e29", plane="xy", bevel=.002).move(0, 0, .002) + tin(l, .022, .014, mat, .005).move(0, 0, .016) + cyl(.014, .016, 12, mat, bevel=.003).move(l * .38)


def step_plate(w=.22, d=.12, drop=.18, mat="paint #3b3d30"):
    """boarding step hanging under the xy plane, outwards = +y"""
    return tin(w, d, .02, mat, .005).move(0, d * .3, -drop) + tube([(-w * .32, 0, 0), (-w * .32, d * .1, -drop)], .011, 8, mat) + tube([(w * .32, 0, 0), (w * .32, d * .1, -drop)], .011, 8, mat) + join([box(w * .9, .008, .006, "rubber").move(0, d * k, -drop + .012) for k in (0, .2, .4, .6)])


def wiper(l=.42, mat="plain #17181a", turn=20):
    """windscreen wiper on the xy plane, pivot at the origin, along +x"""
    return (tube([(0, 0, .02), (l * .62, 0, .018)], .006, 6, mat) + box(l * .8, .012, .014, mat).move(l * .60, 0, .008) + cyl(.02, .03, 12, "paint #3b3d30", bevel=.005)).rot("z", turn)


def mirror(w=.16, h=.10, arm=((0, 0, 0), (.10, .10, .05)), mat="paint #3b3d30"):
    p = tube(arm, .009, 8, mat)
    return p + (tin(.03, w, h, mat, .012) + box(.002, w * .88, h * .85, "steel rough=.03 tarnish=0 wear=0").move(-.016)).move(arm[-1])


def exhaust(pts, r, thick=.006, mat="metal_hot", flare=1.0, seg=22, cone=True, rings=(0, 1)):
    """open exhaust pipe along points: burnt metal, soot inside, a cone in the middle"""
    P = path(pts, max(8, len(pts) * 5))
    k = 1 + (flare - 1) * np.linspace(0, 1, len(P)) ** 2
    Q = np.concatenate([P, P[::-1]])
    R = np.concatenate([r * k, (r - thick) * k[::-1]])
    T, S, U = frames(P)
    S, U = np.concatenate([S, S[::-1]]), np.concatenate([U, U[::-1]])
    a = np.arange(seg) * 2 * np.pi / seg
    g = right(grid(Q[:, None] + (S[:, None] * np.cos(a)[:, None] + U[:, None] * np.sin(a)[:, None]) * R[:, None, None], wrap=True, mat=mat))
    c = g.centers()
    g = g.mat("soot", np.arange(len(c)) >= len(P) * seg)
    out = [g]
    for f in rings:
        i = int(f * (len(P) - 1))
        j = min(max(i, 1), len(P) - 2)
        d = (P[j + 1] - P[j - 1]) / np.linalg.norm(P[j + 1] - P[j - 1])
        o = [(1.0, -.012), (1.05, -.010), (1.05, .010), (1.0, .012)]
        out.append(lathe([(r * k[i] * x, y) for x, y in o], seg, mat, "x").aim(P[i], P[i] + d))
    if cone:
        d = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        out.append(lathe([(r * .42, -min(L * .7, r * 2.2)), (r * .30, -r * .7), (0, -r * .05)], 16, "soot", "x").aim(P[-1], P[-1] + d))
    return join(out)


def hot(name, base="#6d5f52"):
    """burnt steel: brown, blue and grey clouds"""
    n = mat.Net(name)
    a, b = n.noise(.9, 5, .65), n.noise(5, 5, .7, seed=2)
    c = n.mix(n.ramp(a, .3, .7), mat.rgb("#4a3a30"), mat.rgb("#8a7c6e"))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(.6, 3, .5, seed=4), .5, .75), .6), c, mat.rgb("#4d5870"))
    c = n.mix(n.math("MULTIPLY", n.ramp(b, .5, .75), .45), c, mat.rgb("#2c2420"))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .4), .7), c, (.01, .009, .008))
    return n.finish(c, n.math("ADD", .36, n.math("MULTIPLY", b, .25)), .85, n.bump(b, .15, .02))


mat.define("metal_hot", hot)
mat.define("soot", "plain #0c0b0a rough=.95 bumpy=.3")


def winch(l=.75, side=1, mat="paint #55584a", cable=1.2):
    """rescue hoist: arm from the cabin roof (origin) outwards to the side, drum, cable and hook"""
    p = tube(path([(0, 0, 0), (0, l * .5, .10), (0, l, .08)], 12), .035, 12, mat) + cyl(.085, .30, 20, mat, "x", .02).move(-.15, l * .55, .02) + cyl(.06, .12, 18, "gunmetal", "x", .01).move(.15, l * .55, .02) + tin(.12, .12, .14, mat, .02).move(0, l, .03)
    p = p + tube([(0, l, 0), (0, l, -cable)], .004, 5, "forged") + lathe([(.0, -.05), (.02, -.045), (.03, 0), (.02, .045), (.006, .06)], 12, "paint #b08a20").move(0, l, -cable) + tube(path([(0, l, -cable - .05), (0, l + .03, -cable - .09), (0, l, -cable - .13), (0, l - .035, -cable - .10)], 12), .008, 7, "forged")
    p = p + hose([(-.1, 0, .02), (-.12, l * .25, .10), (-.10, l * .5, .08)], .012)
    return p if side > 0 else p.mirror("y")


def lattice(boom, stations, r=.022, mat="paint", diag=.7, seg=8, bay=None):
    """open tail boom of tubes: boom(x) -> list of 3 or 4 corner points at x (going round); stations: x of the cross frames"""
    C = A([boom(x) for x in stations], float)                   # stations, corners, 3
    n = C.shape[1]
    out = [tube(C[:, j], r, seg, mat) for j in range(n)]
    for i in range(len(C)):
        out += [tube([C[i, j], C[i, (j + 1) % n]], r * .72, seg - 2, mat) for j in range(n)]
        out += [ball(r * 1.35, mat, 8).move(C[i, j]) for j in range(n)]
        if i:
            out += [tube([C[i - 1, (j + (i + j) % 2) % n], C[i, (j + 1 - (i + j) % 2) % n]], r * diag, seg - 2, mat) for j in range(n)]
    return join(out)


def guard(pts, r=.016, mat="paint", stays=()):
    """tube guard round a tail rotor through points, with stays (from, to)"""
    return tube(path(pts, len(pts) * 6), r, 10, mat) + join([tube(s, r * .8, 8, mat) for s in stays])


def engine(l=1.5, r=.22, mat="alloy", pipes=5, seed=0, intake=.6, kind="turbine"):
    """bare turboshaft along +x (front to +x), its middle at the origin: casings with flanges, accessories, pipes and wires (Alouette, Bell 47: kind=flat, a flat six-cylinder engine)"""
    rg = np.random.default_rng(seed)
    out = []
    if kind == "turbine":
        q = [(.0, .50), (.35, .50), (.55, .46), (.60, .38), (.60, .30), (.98, .28), (1.0, .20), (1.0, -.02), (.90, -.06), (.90, -.22), (.74, -.26), (.66, -.40), (.60, -.5)]
        out.append(lathe([(a * r, b * l) for a, b in q[::-1]], 28, mat, "x"))
        for x, k in ((.29, 1.04), (.21, 1.06), (-.04, 1.06), (-.24, .95), (-.40, .72)):
            out.append(lathe([(r * k * .94, x * l - .012), (r * k * 1.03, x * l - .010), (r * k * 1.03, x * l + .010), (r * k * .94, x * l + .012)], 28, "iron", "x"))
            out.append(join([bolt((0, 0, 0), (1, 0, 0), .006, washer=False).move(x * l + .01, r * k * .98 * math.cos(a), r * k * .98 * math.sin(a)) for a in np.arange(14) * np.pi / 7]))
        for a, x, s in ((-90, .08, (.20, .14, .11)), (-55, .14, (.12, .10, .09)), (-120, -.02, (.16, .11, .10)), (35, .42, (.10, .09, .12)), (150, .40, (.12, .08, .08))):
            c = V(x * l, (r * .95 + s[2] * .3) * math.cos(math.radians(a)), (r * .95 + s[2] * .3) * math.sin(math.radians(a)))
            out.append((tin(*s, rg.choice(("alloy", "paint #3a3f42", "iron")), .015) + cyl(s[2] * .3, s[0] * .5, 12, "iron", "x", .005).move(s[0] * .4)).rot("x", a + 90).move(c))
        for k in range(pipes):
            a0, a1, x0, x1 = rg.uniform(0, 360), rg.uniform(40, 160), rg.uniform(-.35, 0), rg.uniform(.05, .4)
            t = np.linspace(0, 1, 7)
            a = np.radians(a0 + a1 * t)
            R = r * (1.10 + .05 * np.sin(t * np.pi))
            out.append(tube(path(np.stack([(x0 + (x1 - x0) * t) * l, R * np.cos(a), R * np.sin(a)], 1), 18), rg.choice((.007, .010, .014)), 7, rg.choice(("forged", "copper", "rubber", "paint #7a7466"))))
    else:
        out.append(tin(l * .55, r * 1.1, r * 1.3, mat, .03) + cyl(r * .55, l * .3, 20, mat, "z", .02).move(0, 0, r * .4))
        for i in range(3):
            for s in (-1, 1):
                x = (i - 1) * l * .20 + s * l * .02
                f = [(r * .30, 0)] + [(r * q, r * .10 * k + d) for k in range(8) for q, d in ((.30, 0), (.42, .004), (.42, .010), (.30, .014))] + [(r * .34, r * .95), (r * .25, r * 1.05), (0, r * 1.05)]
                out.append(lathe(f, 18, mat).rot("x", -90 * s).move(x, s * r * .5, 0))
                out.append(tube(path([(x + .03, s * r * 1.3, -r * .25), (x + .02, s * r * 1.25, -r * .75), (x - l * .12, s * r * 1.1, -r * .95), (-l * .5, s * r * 1.0, -r * .95)], 14), r * .10, 9, "metal_hot"))
                out.append(tube(path([(x - .03, s * r * 1.35, r * .2), (x - .03, s * r * .9, r * .55), (0, s * r * .3, r * .7)], 10), r * .05, 7, "rubber"))
    return join(out)


# ---------------------------------------------------------------- the finished helicopter on the game's skeleton
GAME = (22.1, -20.8)                                            # nose and tail of the game's own model


def fresh():
    """Part.through() leaves empty materials behind, and mat.make() would take them for the defined ones: away with them"""
    for m in [m for m in bpy.data.materials if m.name in mat.DEFINED and not m.get("kit")]:
        bpy.data.materials.remove(m)


def shading(p, angle=61):
    """normal of every corner: faces that meet at less than `angle` degrees count by their size (large faces look flat, chamfers round); skins keep their exact normals (attribute nrm)"""
    n, cnt = len(p.lv), np.diff(p.fs)
    face = np.repeat(np.arange(len(cnt)), cnt)
    a, b = p.v[p.lv], p.v[p.lv[np.where(np.arange(n) + 1 == p.fs[1:][face], p.fs[:-1][face], np.arange(n) + 1)]]
    c = np.cross(a - p.v[p.lv[p.fs[:-1]]][face], b - p.v[p.lv[p.fs[:-1]]][face])
    N = np.stack([np.bincount(face, c[:, i], len(cnt)) for i in range(3)], 1)                   # length = twice the size of the face
    U = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    order = np.argsort(p.lv, kind="stable")
    val = np.bincount(p.lv, minlength=len(p.v))
    start = np.cumsum(val) - val
    r = val[p.lv]
    i = np.repeat(np.arange(n), r)
    j = order[start[p.lv][i] + np.arange(len(i)) - np.repeat(np.cumsum(r) - r, r)]
    f, g = face[i], face[j]
    w = ((U[f] * U[g]).sum(1) > math.cos(math.radians(angle))) & (p.sm[f] & p.sm[g]) | (f == g)
    o = np.stack([np.bincount(i[w], N[g[w], k], n) for k in range(3)], 1)
    if "nrm" in p.at:
        e = p.at["nrm"][p.lv]
        o = np.where((np.abs(e).sum(1) > 0)[:, None], e, o)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


class Machine(Figure):
    """a Figure with the shading of real sheet metal"""

    def build(self, collection=None):
        fresh()
        super().build(collection)
        for l, p in self.parts.items():
            me = self.objects[l].data
            me.normals_split_custom_set(shading(p, 48 if l == "crew" else 61).tolist())
            if "nrm" in p.at:
                me.attributes.remove(me.attributes["nrm"])
        return self


class Heli:
    """collects parts in metres and puts them on the skeleton HelicopterA:
    h = Heli("Huey", x=(3.64, -9.05), mast=(0, 3.9), tail=(-8.7, .35, 3.1)); h.add(skin); h.main(*head_bell(...)); h.tail(tail_rotor(...)); return h.figure()"""

    def __init__(self, name, x, mast=(0, 3.5), tilt=0.0, turns="left", tail=None, second=None, tilt2=0.0, body=None):
        """x: nose and tail end of the fuselage; mast: (x, height) of the main rotor hub; tilt: degrees the mast leans forward; turns: left (anticlockwise from above: USA, Britain) or right (France, Soviet Union);
        tail: (x, y, z) of the tail rotor hub; second: (x, height) of the rear hub of a tandem helicopter, tilt2 its lean; body: (x, z) of the centre of gravity"""
        self.name, self.x, self.mast, self.tilt, self.turns, self.tailhub, self.second, self.tilt2 = name, x, mast, tilt, turns, tail, second, tilt2
        self.cg = body or ((mast[0] + second[0]) / 2 if second else mast[0], mast[1] * .42)
        self.items, self.fx, self.k = {}, {}, (GAME[0] - GAME[1]) / (x[0] - x[1])

    def add(self, what, label="fittings", bone="Body", where=None):
        """a Part, a list of parts or a Skin (its parts sort themselves). where: 4x4 matrix or (x, y, z)"""
        if isinstance(what, Skin):
            for p, l in what.parts():
                self.add(p, l, bone)
            return self
        for p in what if isinstance(what, (list, tuple)) else [what]:
            if where is not None:
                p = place(p, where) if np.shape(where) == (4, 4) else p.move(where)
            self.items.setdefault((label, bone), []).append(p)
        return self

    def frame(self, hub, tilt):
        m = np.eye(4)
        m[:3, :3] = rot("y", tilt)
        m[:3, 3] = V(hub[0], 0, hub[1]) - m[:3, :3] @ V(0, 0, hub[1])
        return m

    def main(self, turning, fixed=None):
        """main rotor modelled round the z axis with its real height; a rotor that turns to the right is mirrored here"""
        m = self.frame(self.mast, self.tilt)
        f = (lambda p: p) if self.turns == "left" else (lambda p: p.mirror("y"))
        self.add(place(f(turning), m), "rotor", "MainRotor")
        return self.add(place(f(fixed), m)) if fixed is not None else self

    def rear(self, turning, fixed=None):
        """second main rotor of a tandem helicopter, modelled like the first one; it turns the other way"""
        m = self.frame(self.second, self.tilt2)
        f = (lambda p: p.mirror("y")) if self.turns == "left" else (lambda p: p)
        self.add(place(f(turning), m), "rotor2", "TailRotor")
        return self.add(place(f(fixed), m)) if fixed is not None else self

    def tail(self, rotor):
        return self.add(rotor.move(self.tailhub), "tailrotor", "TailRotor")

    def minigun(self, side, p, scale=1.0):
        """rotary gun whose barrels turn in the attack animation; p: hub of the barrels"""
        a, b = minigun()
        self.fx["Minigun" + side] = p
        self.fx["FX_Minigun" + side] = A(p, float) + (.6, 0, 0)
        return self.add(a.scale(scale).move(p), "guns" + side, "Minigun" + side).add(b.scale(scale).move(p), "guns")

    def point(self, **kw):
        """places of effects: exhaust=(x, y, z), rockets=, guns= (left side; the right one is mirrored) or bone names"""
        for n, p in kw.items():
            for b in dict(exhaust=("FX_Exhaust",), rockets=("FX_RocketLauncher",), guns=("FX_Minigun",)).get(n, (n,)):
                if b in ("FX_RocketLauncher", "FX_Minigun"):
                    self.fx[b + "L"], self.fx[b + "R"] = A(p, float), A(p, float) * (1, -1, 1)
                else:
                    self.fx[b] = A(p, float)
        return self

    def to(self, p):
        """metres -> units of the game"""
        return A(p, float) * self.k + (GAME[0] - self.x[0] * self.k, 0, 0)

    def figure(self, ground="grass", anim="Helicopter_IdleB", **show):
        x1, x0 = self.x
        rear = self.second is not None
        th = V(self.second[0], 0, self.second[1]) if rear else A(self.tailhub if self.tailhub is not None else (x0 + .3, 0, 2), float)
        z = self.mast[1]
        P = dict(Body=(self.cg[0], 0, self.cg[1]), MainRotor=(self.mast[0], 0, z), TailRotor=th, FX_Exhaust=(self.mast[0] - 2, 0, z * .55))
        for i, (a, y, h) in enumerate(((.93, 0, .38), (.82, .5, .55), (.70, -.5, .55), (.55, .6, .55), (.38, 0, .5), (.22, -.3, .5), (.06, .1, .6), (.50, -.8, .35))):
            P["FX_Hitloc_%02d" % (i + 1)] = (x0 + (x1 - x0) * a, y, z * h)
        for s, y in (("L", 1), ("R", -1)):
            P["Minigun" + s], P["FX_RocketLauncher" + s] = (self.cg[0], y * 1.2, z * .3), (self.cg[0] + 1, y * 1.0, z * .2)
        P.update(self.fx)
        for a, b in (("FX_MainRotor", "MainRotor"), ("FX_TailRotor", "TailRotor"), ("FX_MinigunL", "MinigunL"), ("FX_MinigunR", "MinigunR")):
            P.setdefault(a, P[b])
            P[a + "_stationary"] = P[a]
        f = Machine(self.name, "HelicopterA", place={b: tuple(self.to(p)) for b, p in P.items()})
        W = f.sk["world"] = f.sk["world"].copy()
        up = rot("y", self.tilt)
        for n in ("MainRotor", "FX_MainRotor", "FX_MainRotor_stationary"):
            i = f.names.index(n)
            W[i, :3, :3] = up @ (np.eye(3) if self.turns == "left" else rot("x", 180)) @ W[i, :3, :3]
        if rear:                                                # the game turns this bone about its y axis (backwards): y becomes the rear mast
            r2 = rot("y", self.tilt2) @ (rot("x", 90) if self.turns == "left" else rot("x", -90))
            for n in ("TailRotor", "FX_TailRotor", "FX_TailRotor_stationary"):
                i = f.names.index(n)
                W[i, :3, :3] = r2 @ W[i, :3, :3]
        for (l, b), ps in self.items.items():
            p = join(ps)
            c = np.repeat(np.isin(p.mi, [i for i, m in enumerate(p.mats) if m in COATS or m.split()[0] in ("dial", "picture")]), np.diff(p.fs))
            p.uv = np.where(c[:, None], p.uv, p.uv * U7)
            p.at["rest"] = p.v * U7
            p.v = self.to(p.v)
            f.add(p, l, b)
        f.show = dict(ground=ground, anim=anim, **show)
        print("triangles:", {l: len(p.lv) - 2 * (len(p.fs) - 1) for l, p in f.parts.items()})
        return f
