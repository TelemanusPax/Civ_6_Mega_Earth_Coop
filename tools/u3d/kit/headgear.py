"""Headgear of Asia, the Middle East, Africa, indigenous America and Oceania, 1450-1970.
part, cover = make("fez", color="#9a1f1f")      # part: units, rest pose, bone "Head"; cover: hair above these heights (cm) is hidden
Everything is modelled in centimetres round the ear canals (x forward, y left, z up) and moved to the skeleton at the end.
Tools for own pieces: crown/Shell (hats turned round the head's own outline), Wind (cloth wound in overlapping turns), drape (hanging cloth or mail),
fur, strands, feather, plume, tassel, cloth_pattern."""
import functools, math
import numpy as np
import bpy
from . import head, mat
from .core import *

DETAIL, SOFT = 1.0, 0                                            # share of the hairs that are made (set by make), triangles spent on hairs
C0 = np.array([-.8, 0, 4.5])                                     # middle of the skull
RAD = np.pi / 180


# ================================================================ small maths
def noise(P, size=3.0, seed=0):
    """smooth noise -1..1 at points (..., 1 to 3); size of the blobs in cm"""
    P = np.asarray(P, float) / size + 31.7 + seed * 5.37
    i = np.floor(P).astype(np.int64)
    f = P - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    k = P.shape[-1]
    M = np.array([374761393, 668265263, 1440662683], np.int64)[:k]
    out = 0
    for c in range(1 << k):
        b = np.array([c >> j & 1 for j in range(k)])
        h = ((i + b) * M).sum(-1) & 0xffffffff
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
        out = out + np.prod(np.where(b, f, 1 - f), -1) * ((h ^ (h >> 16)) & 0xffff)
    return out / 32767.5 - 1


RNG = lambda seed=0: np.random.default_rng(int(abs(seed)) if np.isscalar(seed) else seed)


def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def level(band, a):
    """height of a line round the head given at front, side and back; a in radians"""
    f, s, b = band
    c = np.cos(a)
    return s + np.where(c > 0, f - s, b - s) * c * c


def lut(T, i, j):
    """bilinear look-up; the second axis goes round"""
    n, m = T.shape[:2]
    i = np.clip(i, 0, n - 1.0001)
    a, b = np.floor(i).astype(int), np.floor(j).astype(int)
    u, v = i - a, j - b
    if T.ndim == 3:
        u, v = u[..., None], v[..., None]
    b0, b1 = b % m, (b + 1) % m
    return (T[a, b0] * (1 - v) + T[a, b1] * v) * (1 - u) + (T[a + 1, b0] * (1 - v) + T[a + 1, b1] * v) * u


def refine(rows, per=4, bev=.07):
    """smooth line through the rows of a profile; a row given twice is a sharp edge (slightly rounded)"""
    R = [np.asarray(r, float) for r in rows]
    runs, cur = [], [R[0]]
    for a, b in zip(R[:-1], R[1:]):
        if np.abs(a - b).max() < 1e-9:
            runs.append(cur)
            cur = [b]
        else:
            cur.append(b)
    runs.append(cur)
    out = []
    for q, r in enumerate(runs):
        p = np.array(r)
        if len(p) > 1:
            if q:
                p[0] = p[0] + (p[1] - p[0]) * min(.4, bev / max(np.linalg.norm(p[1, :3] - p[0, :3]), 1e-6))
            if q < len(runs) - 1:
                p[-1] = p[-1] + (p[-2] - p[-1]) * min(.4, bev / max(np.linalg.norm(p[-2, :3] - p[-1, :3]), 1e-6))
        if len(p) < 3:
            m = max(1, per // 2)
            out += [p[0] + (p[-1] - p[0]) * t for t in np.linspace(0, 1, m + 1)] if len(p) > 1 else [p[0]]
            continue
        h = np.maximum(np.linalg.norm(np.diff(p[:, :3] * (8, 1, 1), axis=0), axis=1), 1e-6)
        d = np.diff(p, axis=0) / h[:, None]
        m = np.zeros_like(p)
        m[1:-1] = (h[:-1, None] * d[1:] + h[1:, None] * d[:-1]) / (h[:-1] + h[1:])[:, None]
        m[0], m[-1] = d[0] * 1.5 - m[1] * .5, d[-1] * 1.5 - m[-2] * .5
        for i in range(len(p) - 1):
            t = np.linspace(0, 1, per, endpoint=False)[:, None]
            out += list((1 + 2 * t) * (1 - t) ** 2 * p[i] + t * (1 - t) ** 2 * h[i] * m[i] + t * t * (3 - 2 * t) * p[i + 1] + t * t * (t - 1) * h[i] * m[i + 1])
        out.append(p[-1])
    return np.array(out)


# ================================================================ the head under the hat
class Skull:
    """how far the head reaches (cm): out() level rings, sph() from the middle of the skull. Taken once from the shared head and kept on disk; width and depth only stretch it"""
    X = -.6
    ANG, Z, E = np.arange(72) * np.pi / 36, np.linspace(-13, 12.2, 48), np.linspace(-70, 90, 41)

    @classmethod
    def base(cls):
        keep, head.ear = head.ear, lambda *a: None
        try:
            s = head.sculpt() if hasattr(head, "sculpt") else head.head(None)
        finally:
            head.ear = keep

        def trace(o, D, n=30):
            r = np.full(D.shape[:-1], 17.0)
            for _ in range(n):
                r = r - s((o + D * r[..., None]).reshape(-1, 3)).reshape(r.shape)
            return np.maximum(r, .2)
        A, Z = np.meshgrid(cls.ANG, cls.Z)
        B, E = np.meshgrid(cls.ANG, cls.E * RAD)
        return dict(R=trace(np.stack([np.full(A.shape, cls.X), 0 * A, Z], -1), np.stack([np.cos(A), np.sin(A), 0 * A], -1)),
                    S=trace(C0, np.stack([np.cos(B) * np.cos(E), np.sin(B) * np.cos(E), np.sin(E)], -1)))

    def __init__(self, w, d):
        self.z, self.e, a = self.Z, self.E, self.ANG
        t = head.store("skull", (getattr(head, "_source", lambda: "")(), "headgear 2"), self.base) if hasattr(head, "store") else self.base()
        self.R, self.S = t["R"], t["S"]
        if (w, d) != (1, 1):                                     # the same rays seen on the unstretched head
            def solve(f, r):
                for _ in range(12):
                    r = r * np.clip(f(r), .7, 1.4)
                return r
            A, Z = np.meshgrid(a, self.z)
            R0, S0 = self.R, self.S

            def ring_(r):
                x, y = (self.X + r * np.cos(A)) / d - self.X, r * np.sin(A) / w
                return lut(R0, (Z - self.z[0]) / (self.z[1] - self.z[0]), np.arctan2(y, x) * 36 / np.pi) / np.maximum(np.hypot(x, y), 1e-6)
            B, E = np.meshgrid(a, self.e * RAD)
            D = np.stack([np.cos(B) * np.cos(E), np.sin(B) * np.cos(E), np.sin(E)], -1)

            def ball_(r):
                P = (C0 + D * r[..., None]) / (d, w, 1) - C0
                l = np.linalg.norm(P, axis=-1)
                return lut(S0, (np.arcsin(np.clip(P[..., 2] / np.maximum(l, 1e-6), -1, 1)) / RAD - self.e[0]) / (self.e[1] - self.e[0]), np.arctan2(P[..., 1], P[..., 0]) * 36 / np.pi) / np.maximum(l, 1e-6)
            self.R, self.S = solve(ring_, R0), solve(ball_, S0)
        f = np.maximum((self.R[:, None] * np.cos(a[:, None] - a)[None]).max(2), 0)                  # support lines -> the outline a taut cloth takes
        c = np.cos(a[:, None] - a)
        self.H = np.where(c > .05, f[:, None] / np.maximum(c, .05), 99).min(2)
        A, E = np.meshgrid(a, self.e * RAD)
        P = C0 + np.stack([np.cos(A) * np.cos(E), np.sin(A) * np.cos(E), np.sin(E)], -1) * self.S[..., None]
        self.SE = self.S + self.ear(np.arctan2(P[..., 1], P[..., 0] - self.X), P[..., 2]) * np.cos(E)

    @staticmethod
    def ear(a, z):
        """what an ear adds under cloth (cm)"""
        a = np.abs((np.asarray(a) / RAD + 180) % 360 - 180)
        d = np.hypot((a - 96) / 21, (np.asarray(z) - .7) / 4.0)
        return 1.95 * smooth(1.42 - d, 0, .55)

    def out(self, a, z, hull=False, ears=False):
        """distance of the skin from the upright axis at angle a (radians) and height z"""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        r = lut(self.H if hull else self.R, (z - self.z[0]) / (self.z[1] - self.z[0]), a * 36 / np.pi)
        return r + self.ear(a, z) if ears else r

    def ring(self, a, z, off=0.0, hull=False, ears=False):
        r = self.out(a, z, hull, ears) + off
        return np.stack([self.X + r * np.cos(a), r * np.sin(a), np.broadcast_to(z, np.shape(r))], -1)

    def sph(self, D, ears=False):
        """distance of the skin from C0 along unit directions"""
        el, a = np.arcsin(np.clip(D[..., 2], -1, 1)) / RAD, np.arctan2(D[..., 1], D[..., 0])
        return lut(self.SE if ears else self.S, (el - self.e[0]) / (self.e[1] - self.e[0]), a * 36 / np.pi)

    def far(self, D, c=C0, ears=False):
        """the same seen from another point c inside the head"""
        o = np.asarray(c, float) - C0
        if not o.any():
            return self.sph(D, ears)
        r = np.full(D.shape[:-1], 9.0)
        for _ in range(9):
            P = o + D * r[..., None]
            l = np.linalg.norm(P, axis=-1)
            r = r * np.clip(self.sph(P / np.maximum(l, 1e-6)[..., None], ears) / np.maximum(l, 1e-6), .4, 1.8)
        return r


@functools.lru_cache(16)
def _skull(w, d):
    return Skull(w, d)


def skull(fit=(1, 1)):
    return _skull(round(float(fit[0]), 2), round(float(fit[1]), 2))


# ================================================================ closed surfaces round the head
def sheet(P, mat="linen", wrap=True, flip=False, uv=None):
    """grid() whose collapsed first or last ring becomes a single point"""
    P = np.asarray(P, float)
    r, c = P.shape[:2]
    p = grid(P, wrap=wrap, mat=mat, flip=flip, uv=uv)
    m = np.arange(r * c)
    for k in (0, r - 1):
        if np.ptp(P[k], axis=0).max() < 1e-6:
            m[k * c:k * c + c] = k * c
    if (m == np.arange(r * c)).all():
        return p
    lv, t = m[p.lv].reshape(-1, 4), p.uv.reshape(-1, 4, 2)
    bad = lv == np.roll(lv, -1, 1)
    tri = bad.any(1)
    q = Part(p.v, lv=np.concatenate([lv[~tri].ravel(), lv[tri][~bad[tri]]]), uv=np.concatenate([t[~tri].reshape(-1, 2), t[tri][~bad[tri]]]),
             fs=np.concatenate([np.arange((~tri).sum()) * 4, (~tri).sum() * 4 + np.arange(tri.sum() + 1) * 3]), mat=mat)
    return q.keep(np.ones(len(q.fs) - 1, bool))


class Shell:
    """a surface P (rows, n, 3) round the head, rows from the lining over the band edge (row k) up to the crown.
    Places on it: a = degrees round the head (0 front, 90 left), u = cm along the outside from the band edge upwards."""

    def __init__(self, P, k=0):
        self.P, self.k = np.asarray(P, float), k
        self.axis, self.o, self.T = np.array([0, 0, 1.0]), np.array([Skull.X, 0, 4.0]), np.eye(3)
        self.measure()

    def measure(self):
        P = self.P
        s = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
        self.u = np.concatenate([[0], np.cumsum(s)])
        self.u -= self.u[self.k]
        du = np.gradient(P, axis=0)
        da = np.roll(P, -1, 1) - np.roll(P, 1, 1)
        n = np.cross(da, du)
        l = np.linalg.norm(n, axis=2, keepdims=True)
        n = np.where(l > 1e-7, n / np.maximum(l, 1e-9), 0)
        for r in (0, -1):                                       # collapsed ends point along the axis
            if (np.linalg.norm(n[r], axis=1) < .5).any():
                n[r] = unit(n[1 if r == 0 else -2].mean(0))
        self.N, self.U = n, unit(du)
        self.top = self.u[-1]

    def _ij(self, a, u):
        a, u = np.broadcast_arrays(np.asarray(a, float), np.asarray(u, float))
        return np.interp(u, self.u, np.arange(len(self.u))), a / 360 * self.P.shape[1]

    def at(self, a, u, off=0.0):
        """points on the surface, off cm above it"""
        i, j = self._ij(a, u)
        return lut(self.P, i, j) + unit(lut(self.N, i, j)) * np.asarray(off, float)[..., None]

    def normal(self, a, u):
        return unit(lut(self.N, *self._ij(a, u)))

    def frame(self, a, u, off=0.0):
        """4x4: x out of the surface, y to the wearer's left (at the front), z up along the surface"""
        n = self.normal(a, u)
        z = lut(self.U, *self._ij(a, u))
        y = unit(np.cross(z, n))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = n, y, np.cross(n, y), self.at(a, u, off)
        return m

    def put(self, part, a=0, u=3, off=0.0, turn=0):
        """a piece modelled at the origin, seen from +x, set on the surface"""
        return part.rot("x", turn).xf(self.frame(a, u, off)) if turn else part.xf(self.frame(a, u, off))

    def push(self, fn):
        """moves the surface along its normals; fn(points, a in degrees, u) -> cm"""
        r, n = self.P.shape[:2]
        A, U = np.meshgrid(np.arange(n) * 360 / n, self.u)
        d = np.broadcast_to(fn(self.P, A, U), (r, n)) * (np.arange(r) >= self.k)[:, None]
        q = Shell(self.P + self.N * d[..., None], self.k)
        q.axis, q.o, q.T = self.axis, self.o, self.T
        return q

    def crumple(self, amp=.2, size=3.0, seed=0, squeeze=(1, 1, 1), lo=0.0, hi=99):
        """soft dents; squeeze makes the noise longer in a direction (z .4 = upright folds)"""
        def fn(P, A, U):
            return amp * noise(P * squeeze, size, seed) * smooth(U, lo, lo + 1.5) * (1 - smooth(U, hi - 1.5, hi))
        return self.push(fn)

    def part(self, mat="wool", u0=None, u1=None, uv=None):
        """the surface as a Part; u0, u1: only between these heights; uv: None lengths, 'polar' rows run round and strips up to the top, 'flat' a woven sheet laid over the top"""
        m = (self.u >= (self.u[0] if u0 is None else u0) - 1e-6) & (self.u <= (self.top if u1 is None else u1) + 1e-6)
        P = self.P[m]
        if uv:
            n, h = P.shape[1], np.where(np.arange(len(self.u)) < self.k, self.u[0] - self.u, self.top - self.u)[m]
            a = np.arange(n + 1) * 2 * np.pi / n
            r = np.linalg.norm((self.P[self.k] - self.P[-1]) @ self.T[:, :2], axis=1).mean()
            uv = np.stack(np.broadcast_arrays(a[None] * r, h[:, None]), -1) if uv == "polar" else np.stack([h[:, None] * np.cos(a), h[:, None] * np.sin(a)], -1)
        return sheet(P, mat, uv=uv)

    def belt(self, u0, u1, t=.25, mat="wool", a0=None, a1=None, n=None, seg=5, sink=.12, bulge=.0):
        """a raised band on the surface between the heights u0 and u1 (numbers, or functions of the angle in degrees)"""
        ring_ = a0 is None
        a0, a1 = (0, 360) if ring_ else (a0, a1)
        n = n or max(4, int(self.P.shape[1] * abs(a1 - a0) / 360))
        a = np.linspace(a0, a1, n, endpoint=not ring_)
        lo, hi = (np.broadcast_to(f(a) if callable(f) else f, a.shape) for f in (u0, u1))
        x = np.concatenate([[0, 0, .04], np.linspace(.04, .96, seg)[1:-1], [.96, 1, 1]])
        y = np.concatenate([[-sink, t * .6, t], t + bulge * np.sin(np.linspace(0, np.pi, seg))[1:-1], [t, t * .6, -sink]])
        P = np.stack([self.at(a, lo + (hi - lo) * i, np.full(n, j)) for i, j in zip(x, y)])
        if not ring_:                                           # close the ends
            e = [self.at(np.full(len(x), k), l + (h - l) * x, np.full(len(x), -sink)) for k, l, h in ((a0, lo[0], hi[0]), (a1, lo[-1], hi[-1]))]
            P = np.concatenate([e[0][:, None], P, e[1][:, None]], 1)
        return sheet(P, mat, wrap=ring_)

    def path(self, pts, n=None, off=0.0, closed=False):
        """smooth line through places (a, u) or (a, u, off) on the surface -> points"""
        q = np.asarray(pts, float)
        n = n or max(12, len(q) * 6)
        q = path(q, n, closed) if len(q) > 2 or closed else q[0] + (q[-1] - q[0]) * np.linspace(0, 1, n)[:, None]
        return self.at(q[:, 0], q[:, 1], off + (q[:, 2] if q.shape[1] > 2 else 0))

    def cord(self, pts, r=.15, mat="wool", closed=False, twist=False, off=None, n=None):
        """a cord along places on the surface"""
        P = self.path(pts, n, r * .7 if off is None else off, closed)
        if twist:
            return rope(np.concatenate([P, P[:1]]) if closed else P, r, mat=mat)
        return tube(P, r, 8, mat, closed=closed)

    def ringcord(self, u=0.0, r=.15, mat="wool", n=72, off=None, twist=False):
        """a cord all the way round"""
        a = np.arange(n) * 360 / n
        P = self.at(a, u, r * .5 if off is None else off)
        return rope(np.concatenate([P, P[:1]]), r, turns=int(200 / (r * 40)) or 1, mat=mat) if twist else tube(P, r, 8, mat, closed=True)

    def spots(self, n, u0, u1, rng, a0=0, a1=360):
        """n random places (a, u), evenly spread over the area"""
        uu = np.linspace(max(u0, self.u[0]), min(u1, self.top), 60)
        L = np.linalg.norm(np.diff(self.at(np.arange(0, 361, 10)[:, None], uu[None]), axis=0), axis=2).sum(0) + 1e-6
        c = np.concatenate([[0], np.cumsum((L[1:] + L[:-1]) / 2)])
        return rng.uniform(a0, a1, n), np.interp(rng.random(n) * c[-1], c, uu)


def crown(rows, band=(5.8, 4.4, 1.8), fit=(1, 1), room=.6, n=72, per=4, relax=5.0, tilt=0.0, roll=0.0, bev=.07):
    """a hat built up from the head's own outline. rows: (k, d, h, round=0, dx=0): ring = k x outline + d cm outwards, h cm above the band line,
    round = 0 the head's oval .. 1 a circle, dx = moved forward. Start inside (the lining), a row with d=0,h=0 is the band edge, end with k=0 at the top.
    band: heights of the edge at front, side, back; room: space for hair; relax: over this height the curved edge becomes level; tilt/roll: extra turn back / to the left (degrees)"""
    sk = skull(fit)
    a = np.arange(n) * 2 * np.pi / n
    B = sk.ring(a, level(band, a), room)
    th = math.atan2(B[0, 2] - B[n // 2, 2], B[0, 0] - B[n // 2, 0])                               # the band is higher in front
    o = np.array([(B[0, 0] + B[n // 2, 0]) / 2, 0, (B[0, 2] + B[n // 2, 2]) / 2])
    T = rot("y", -math.degrees(th) - tilt) @ rot("x", -roll)
    L = (B - o) @ rot("y", -math.degrees(th))
    R, dz, m = np.hypot(L[:, 0], L[:, 1]), L[:, 2], 0
    ang = np.arctan2(L[:, 1], L[:, 0])
    m = R.mean()
    rows = [tuple(r) + (0,) * (5 - len(r)) for r in rows]
    S = refine(rows, per, bev)
    k = int(np.argmin(np.abs(S[:, 0] - 1) * 50 + np.abs(S[:, 1]) + np.abs(S[:, 2])))
    P = []
    for kk, d, h, rd, dx in S:
        r = kk * (R * (1 - rd) + m * rd) + d
        P.append(np.stack([r * np.cos(ang) + dx, r * np.sin(ang), h + dz * (1 - smooth(abs(h), 0, relax))], 1) if kk or d else np.repeat([[dx, 0, h]], n, 0))
    s = Shell(np.array(P) @ T.T + o, k)
    s.axis, s.o, s.T = T[:, 2], o, T
    return s


def close(P, t):
    """thickness for an open surface P (rows, columns, 3): both sides and the edges in one skin (wrap=False sheets)"""
    P = np.asarray(P, float)
    n = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    A, B = P + n * t / 2, P - n * t / 2
    r, c = P.shape[:2]
    out = np.concatenate([A, B[:, ::-1]], 1)                    # a flat tube round the rows
    return out


# ================================================================ cloth wound in turns
class Wind:
    """winds strips of cloth over a body so that each lies on the ones before it.
    base(D) -> distance from c along unit directions D: use Wind.over(skull, pad) or Wind.egg(radii)"""
    M = 2.75

    def __init__(self, base, c=C0, n=250, mat="linen #d8d0c0", low=.45):
        self.base, self.c, self.n, self.mat, self.low = base, np.asarray(c, float), n, mat, low
        self.H = np.zeros((n, n))
        self.parts, self.laps = [], []

    @staticmethod
    def over(fit=(1, 1), pad=(.6, .6, .6, .6), c=C0, ears=True):
        """the head with padding at front, side, back and top (cm)"""
        sk = skull(fit)
        f, s, b, t = pad

        def fn(D):
            h = np.hypot(D[..., 0], D[..., 1])
            c_ = D[..., 0] / np.maximum(h, 1e-6)
            p = s + np.where(c_ > 0, f - s, b - s) * c_ * c_
            return sk.far(D, c, ears) + p + (t - p) * smooth(D[..., 2], .15, 1.0)
        return fn

    @staticmethod
    def egg(r, up=0.0, power=2.0, fit=(1, 1), pad=.6, c=C0, back=0.0):
        """an egg with half axes r (cm), its middle up cm above c and back cm behind it; never smaller than the head"""
        sk, r, o = skull(fit), np.asarray(r, float), np.array([-back, 0, up])

        def fn(D):
            q = np.full(D.shape[:-1], float(r.mean()))
            for _ in range(14 if o.any() else 1):
                P = (D * q[..., None] - o) / r
                e = ((np.abs(P) ** power).sum(-1)) ** (1 / power)
                q = q / e if not o.any() else q * (1 + .75 * np.clip(1 / np.maximum(e, .05) - 1, -.5, .8))
            h = sk.far(D, c, True) + pad
            return np.maximum(q, h) + .5 * np.exp(-((q - h) / .9) ** 2)
        return fn

    def _ij(self, D):
        th, a = np.arccos(np.clip(D[..., 2], -1, 1)), np.arctan2(D[..., 1], D[..., 0])
        k = (self.n - 1) / (2 * self.M)
        return np.clip((th * np.cos(a) + self.M) * k, 0, self.n - 1.001), np.clip((th * np.sin(a) + self.M) * k, 0, self.n - 1.001)

    def look(self, D):
        """height of the cloth so far"""
        return lut(self.H, *self._ij(D))

    def splat(self, D, h):
        T = np.zeros_like(self.H)
        D = np.concatenate([D] + [D[:-1] * (1 - q) + D[1:] * q for q in (.25, .5, .75)])
        h = np.concatenate([h] + [h[:-1] * (1 - q) + h[1:] * q for q in (.25, .5, .75)])
        i, j = self._ij(unit(D))
        np.maximum.at(T, (np.round(i).astype(int).ravel(), np.round(j).astype(int).ravel()), h.ravel())
        E = T.copy()
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                E = np.maximum(E, np.roll(T, (x, y), (0, 1)))
        self.H = np.maximum(self.H, E)

    def line(self, way, closed=True, n=None):
        """directions along a way: four elevations (front, left, back, right) in degrees seen from c, or a list of (angle, elevation)"""
        w = np.asarray(way, float)
        if w.ndim == 1:
            f, l, b, r = w
            a = np.linspace(0, 360, n or 84, endpoint=False) * RAD + np.pi
            e = (f + l + b + r) / 4 + (f - b) / 2 * np.cos(a) + (l - r) / 2 * np.sin(a) + (f + b - l - r) / 4 * np.cos(2 * a)
        else:
            q = np.stack([np.cos(w[:, 0] * RAD) * np.cos(w[:, 1] * RAD), np.sin(w[:, 0] * RAD) * np.cos(w[:, 1] * RAD), np.sin(w[:, 1] * RAD)], 1)
            return unit(path(q, n or max(20, len(q) * 12), closed))
        e = e * RAD
        return np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1)

    def lap(self, way, w=5.0, t=.45, folds=3, fold=.3, closed=True, n=None, seed=0, mat=None, wander=1.0, taut=2.0, ends=(0, 0), edge=.45, lift=0.0, crease=.45, keep=True):
        """one turn of cloth: w wide, t thick, gathered into so many folds of depth fold; ends: cm over which an open strip narrows"""
        rng = RNG(seed + 11)
        d = self.line(way, closed, n)
        m = len(d)
        R = self.base(d)
        P0 = d * R[:, None]
        tn = unit(np.roll(P0, -1, 0) - np.roll(P0, 1, 0)) if closed else unit(np.gradient(P0, axis=0))
        side = unit(np.cross(tn, d))                             # across the strip
        seg = np.linalg.norm(np.diff(P0, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        ds = s[-1] / (m - 1)
        cut = np.cumsum(np.concatenate([[0], rng.uniform(.6, 1.4, folds)]))
        cut = cut / cut[-1] * 2 - 1
        v, hh, own = [], [], []
        for i in range(folds):
            for f, y in ((0, 0), (.16, .72), (.5, 1), (.84, .72)):
                v.append(cut[i] + (cut[i + 1] - cut[i]) * f), hh.append(y), own.append(i)
        v.append(1), hh.append(0), own.append(folds - 1)
        v, hh, own = np.array(v), np.array(hh), np.array(own)
        wob = noise(np.stack([s, 0 * s + seed * 3.1], 1), 9.0, seed) if not closed else noise(P0, 9.0, seed)
        V = v[None] + wander * .22 * wob[:, None] * (1 - v[None] ** 2)
        ww = np.full(m, w / 2) * (1 + .10 * wander * noise(P0, 12.0, seed + 4))
        if not closed:
            for e, x in zip(ends, (s, s[-1] - s)):
                if e:
                    ww = ww * (.25 + .75 * smooth(x, 0, e))
        al = V * (ww / R)[:, None]
        D = unit(d[:, None] * np.cos(al)[..., None] + side[:, None] * np.sin(al)[..., None])
        U0 = self.look(D)
        x = np.arange(m)
        g = np.abs(x[:, None] - x[None])
        g = np.minimum(g, m - g) if closed else g
        K = np.exp(-(g * ds / taut) ** 2 / 2)
        K /= K.sum(1, keepdims=True)
        U = U0
        for _ in range(3):
            U = np.maximum(U0, K @ U)
            U[:, 1:-1] = np.maximum(U0[:, 1:-1], (U[:, :-2] + 2 * U[:, 1:-1] + U[:, 2:]) / 4)
        U = .5 * U + .5 * (K @ U)
        body_ = edge + (1 - edge) * np.sqrt(np.clip(1 - np.abs(v) ** 5, 0, 1))
        A = fold * (.62 + .38 * np.stack([noise(np.concatenate([P0, ], 1) + i * 7.7, 7.0, seed + i) for i in range(folds)], 1))[:, own]
        h = U + lift + t * body_[None] + A * (hh[None] - .35) * (.35 + .65 * np.sqrt(np.clip(1 - v[None] ** 6, 0, 1)))
        if crease:                                               # slanting creases where the cloth was pulled tight
            q = np.stack(np.broadcast_arrays(s[:, None] * .30 + V * w * .55, V * w * 1.0 - s[:, None] * .05, 0 * V + seed * 2.3), -1)
            h = h - crease * t * np.clip(1 - np.abs(noise(q, 1.5, seed + 3)) * 3.2, 0, 1) * (1 - v[None] ** 4)
        if not closed:                                           # ends sink under the neighbours
            for e, x_ in zip(ends, (s, s[-1] - s)):
                if e:
                    h = h - (t + .25) * (1 - smooth(x_, 0, e * .6))[:, None]
        B = self.base(D)
        low = np.where(U0 < .05, -self.low, U0 - .12)
        X = np.concatenate([D[:, :1], D, D[:, -1:]], 1) * np.concatenate([(B + np.minimum(low, h - .1))[:, :1], B + h, (B + np.minimum(low, h - .1))[:, -1:]], 1)[..., None]
        if keep:
            self.splat(D, np.maximum(h, 0))
        vv = np.concatenate([[v[0] - .15], v, [v[-1] + .15]]) * w / 2
        P = X.transpose(1, 0, 2) + self.c
        if closed:
            sl = np.concatenate([s, [s[-1] + ds]])
            uv = np.stack(np.meshgrid(sl, vv + rng.uniform(0, 40)), -1)
        else:
            uv = np.stack(np.meshgrid(s, vv + rng.uniform(0, 40)), -1)
        p = sheet(P, mat or self.mat, wrap=closed, uv=uv, flip=True)
        self.laps.append((len(self.parts), np.concatenate([D[:, :1], D, D[:, -1:]], 1).transpose(1, 0, 2).reshape(-1, 3), np.concatenate([h[:, :1], h, h[:, -1:]], 1).T.ravel()))
        self.parts.append(p)
        return p

    def done(self):
        """the finished parts, without the faces that later turns cover"""
        E = self.H
        for x in range(-2, 3):
            for y in range(-2, 3):
                E = np.minimum(E, np.roll(self.H, (2 * x, 2 * y), (0, 1)))
        for k, D, h in self.laps:
            p = self.parts[k]
            hid = lut(E, *self._ij(D)) > h + .15
            m = np.minimum.reduceat(hid[p.lv].astype(int), p.fs[:-1]) == 1
            if m.any() and not m.all():
                self.parts[k] = p.keep(~m)
        self.laps = []
        return self.parts

    def rope(self, way, r=.9, strands=3, pitch=9.0, closed=True, n=None, mat=None, seed=0, flat=.85, keep=True, folds=0):
        """a turn of twisted cloth"""
        d = self.line(way, closed, n or 100)
        m = len(d)
        B = self.base(d)
        P0 = d * B[:, None]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=1))])
        tn = unit(np.roll(P0, -1, 0) - np.roll(P0, 1, 0)) if closed else unit(np.gradient(P0, axis=0))
        side = unit(np.cross(tn, d))
        U0 = np.max([self.look(unit(d + side * (q * r / B)[:, None])) for q in (-.3, 0, .3)], 0)
        x = np.arange(m)
        g = np.abs(x[:, None] - x[None])
        g = np.minimum(g, m - g) if closed else g
        K = np.exp(-(g * s[-1] / m / 1.6) ** 2 / 2)
        K /= K.sum(1, keepdims=True)
        U = U0
        for _ in range(3):
            U = np.maximum(U0, K @ U)
        rr = r * (1 + .08 * noise(P0, 6.0, seed))
        L = s[-1] + (s[1] if closed else 0)
        turns = max(1, round(L / pitch)) if closed else L / pitch
        o = P0 + d * (U + rr * flat * .9)[:, None]
        for k in range(strands):
            a = 2 * np.pi * (s / L * turns + k / strands)
            q = o + (side * np.cos(a)[:, None] + d * (np.sin(a) * flat)[:, None]) * (rr * .5)[:, None]
            p = tube(q, rr * .56, 14, mat or self.mat, closed=closed).move(self.c)
            if folds:
                p.v += p.normals() * (.13 * r * (np.abs(np.sin(np.tile(np.arange(14) * np.pi / 14 * folds, m) + np.repeat(s, 14) * .35 + k)) - .6))[:, None]
            f = p.v[p.lv].reshape(-1, 4, 3) if (np.diff(p.fs) == 4).all() else None
            if f is not None:                                    # the side towards the head is never seen
                nn = unit(np.cross(f[:, 1] - f[:, 0], f[:, 3] - f[:, 0]))
                p = p.keep((nn * unit(f.mean(1) - self.c)).sum(1) > -.45)
            self.parts.append(p)
        if keep:
            w = np.linspace(-1, 1, 7)
            D = unit(d[:, None] + side[:, None] * (w[None, :, None] * (rr / B)[:, None, None]))
            self.splat(D, U[:, None] + 2 * (rr * flat)[:, None] * np.sqrt(1 - w[None] ** 2 * .9))
        return self.parts[-1]

    def dome(self, lo=-10, hi=90, n=72, rows=20, mat=None, folds=0, fold=.2, off=0.0):
        """the body itself as a cloth cap, with folds running to the crown"""
        a, e = np.arange(n) * 2 * np.pi / n, np.linspace(lo, hi, rows) * RAD
        A, E = np.meshgrid(a, e)
        D = np.stack([np.cos(A) * np.cos(E), np.sin(A) * np.cos(E), np.sin(E)], -1)
        R = self.base(D) + off
        if folds:
            R = R + fold * (np.abs(np.sin(A * folds / 2 + .6 * noise(D * 10, 6.0))) ** .7 - .5) * np.cos(E) ** .5
        p = sheet(D * R[..., None] + self.c, mat or self.mat)
        self.parts.append(p)
        return p

    def spot(self, a, e, off=0.0):
        """point and outward direction on the wound cloth"""
        d = self.line([(a, e), (a, e)], True, 1)[0] if False else np.array([math.cos(a * RAD) * math.cos(e * RAD), math.sin(a * RAD) * math.cos(e * RAD), math.sin(e * RAD)])
        return self.c + d * (self.base(d[None])[0] + self.look(d[None])[0] + off), d


# ================================================================ hanging things
def ribbon(P, w=4.0, t=.12, folds=2, fold=.3, up=None, mat="linen #d8d0c0", seed=0, spread=1.0, seg=5):
    """a strip of cloth with thickness along points P (cm): w wide (number or one per point), waved into folds; up: outward side per point"""
    P = np.asarray(P, float)
    n = len(P)
    T, S, N = frames(P, up)
    m = max(4, int(folds * seg)) + 1
    x, s = np.linspace(-1, 1, m), np.linspace(0, 1, n)
    w = np.broadcast_to(np.asarray(w, float), (n,)) * np.linspace(1, spread, n)
    ph = RNG(seed).uniform(0, 6)
    y = np.sin((x[None] * folds + .35 * noise(np.stack([s * 8, 0 * s + seed], 1), 2.5, seed)[:, None]) * np.pi + ph) * fold
    return slab(P[:, None] + S[:, None] * (x[None, :, None] * w[:, None, None] / 2) + N[:, None] * y[..., None], t, mat)


def slab(top, t=.12, mat="linen #d8d0c0", flip=False):
    """an open surface (rows, columns, 3) as cloth, leather or plate of thickness t"""
    top = np.asarray(top, float)
    n = unit(np.cross(np.gradient(top, axis=1), np.gradient(top, axis=0)))
    t = np.broadcast_to(np.asarray(t, float), top.shape[:2])[..., None]
    A, B = top + n * t / 2, top - n * t / 2
    q = join([sheet(A, mat, False, flip), sheet(B, mat, False, not flip)])
    r, c = top.shape[:2]
    rim = np.concatenate([np.arange(c), np.arange(1, r) * c + c - 1, (r - 1) * c + np.arange(c - 1)[::-1], np.arange(1, r - 1)[::-1] * c])
    X = np.stack([B.reshape(-1, 3)[rim], (A + B).reshape(-1, 3)[rim] / 2 + unit(np.cross(n.reshape(-1, 3)[rim], np.roll(top.reshape(-1, 3)[rim], -1, 0) - np.roll(top.reshape(-1, 3)[rim], 1, 0))) * -t.reshape(-1, 1)[rim] * .3, A.reshape(-1, 3)[rim]])
    return q + sheet(X, mat, True, flip)


def hang(p, L=20.0, out=(0, 0, 0), n=16, fit=(1, 1), gap=.8, stiff=.72):
    """points of something hanging from p, kept off head and neck; out: direction and strength at the start"""
    sk = skull(fit)
    P, v = [np.asarray(p, float)], np.asarray(out, float)
    for i in range(n - 1):
        v = v * stiff + np.array([0, 0, -1.0]) * (1 - stiff) * 1.6
        q = P[-1] + unit(v) * L / (n - 1)
        a, r = math.atan2(q[1], q[0] - sk.X), math.hypot(q[1], q[0] - sk.X)
        b = abs(a) / RAD
        if q[2] < -6 and 44 < b < 145:                          # slides off the shoulder, forwards or backwards
            a += math.copysign(((44 if b < 104 else 145) - b) * RAD * min(.5, .16 * L / (n - 1)), a)
            q[0], q[1] = sk.X + r * math.cos(a), r * math.sin(a)
        lim = max(float(sk.out(a, max(q[2], -12.5), True, True)), shoulder(a, q[2])) + gap
        if r < lim and q[2] < 9:
            q[0], q[1] = sk.X + lim * math.cos(a), lim * math.sin(a)
        P.append(q)
    return np.array(P)


def shoulder(a, z):
    """how far the neck and shoulders of a clothed man reach out below the jaw"""
    return np.abs(np.sin(a)) ** 1.5 * np.clip(7.2 + 1.15 * (-8.0 - np.asarray(z, float)), 0, 14) * (np.asarray(z) < -8)


def drop(edge, length=12.0, a0=None, a1=None, rows=12, flare=.12, folds=9, fold=.5, fit=(1, 1), gap=.7, seed=0, hug=.35, n=None, sink=0.0, over=None):
    """the surface (rows from the top down, columns) of something hanging from an edge: edge(a in degrees) -> points (cm). length: number or function of the angle;
    a0..a1: only this part (open in front: 60, 300); flare: outward share of the length, folds: waves round the whole circle, hug: how fast it may come in towards the neck"""
    whole = a0 is None
    A0, A1 = (0, 360) if whole else (a0, a1)
    n = n or max(16, int(folds * 8 * abs(A1 - A0) / 360), int(abs(A1 - A0) / 5))
    a = np.linspace(A0, A1, n, endpoint=not whole)
    top = np.asarray(edge(a), float)
    top = top - unit((top - (Skull.X, 0, 0)) * (1, 1, 0)) * sink
    sk = skull(fit)
    ar, r = np.arctan2(top[:, 1], top[:, 0] - sk.X), np.hypot(top[:, 0] - sk.X, top[:, 1])
    L = np.broadcast_to(length(a) if callable(length) else length, a.shape).astype(float)
    ph = RNG(seed).uniform(0, 6)
    cs = np.stack([np.cos(ar), np.sin(ar)], 1)
    wav = np.sin(a * RAD * folds + ph + 1.3 * noise(cs, .7, seed)) * (.7 + .3 * noise(cs, .4, seed + 1))
    P = [top]
    for i in range(1, rows):
        q = i / (rows - 1)
        z = top[:, 2] - L * q
        lim = np.maximum(sk.out(ar, np.clip(z, -12.5, 12), True, True), shoulder(ar, z)) + gap
        r = np.maximum(r - hug * L / rows, lim) + flare * L / rows
        rr = r + fold * smooth(q, 0, .7) * wav + fold * .25
        P.append(np.stack([sk.X + rr * np.cos(ar), rr * np.sin(ar), z], 1))
    return np.array(P)


def drape(edge, length=12.0, a0=None, a1=None, t=.14, mat="linen #d8d0c0", border=None, **kw):
    """cloth, felt or mail hanging from an edge, see drop(); border: (cm, material) along the lower edge"""
    P = drop(edge, length, a0, a1, **kw)[::-1]
    P = np.concatenate([P, P[:, :1]], 1) if a0 is None else P
    if border:
        k = max(1, int(round(border[0] / np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).max() * (len(P) - 1))))
        return slab(P[:k + 1], t * 1.15, border[1]) + slab(P[k:], t, mat)
    return slab(P, t, mat)


def cowl(window=(62, 1.5, 5.0, 8.0), hem=-12.0, pad=.6, top=None, folds=0, fold=.25, t=.22, mat="wool #20202a", fit=(1, 1), n=84, hug=.5, flare=0.0, seed=0, rows=(13, 14), open=False, wave=.0, solid=True):
    """a hood over head and neck with an opening for the face. window: (half angle, height of its corners, how far it opens upwards, downwards); open=True: open down to the hem.
    hem: height of the lower edge (number or function of the angle), pad: distance from the head (number or fn(directions)), top: extra height of the crown"""
    sk = skull(fit)
    w, zc, up, dn = window
    a = np.concatenate([np.linspace(-w, w, n // 3, endpoint=False), np.linspace(w, 360 - w, n - n // 3, endpoint=False)]) if w else np.arange(n) * 360 / n
    ar = a * RAD
    in_ = np.sqrt(np.clip(1 - (a / max(w, 1e-6)) ** 2, 0, 1)) if w else 0 * a
    in_ = np.where(np.abs(a) <= w, in_, 0)
    pf = pad if callable(pad) else (lambda D: np.full(D.shape[:-1], float(pad)) + (top or 0) * smooth(D[..., 2], .3, 1))
    fz = (lambda a, z: fold * np.sin(a * folds + 1.5 * noise(np.stack([np.cos(a) * 3, np.sin(a) * 3, 0 * a + z * .15], -1), 1.6, seed))) if folds else (lambda a, z: 0 * a)

    def end(z):                                                 # elevation at which the padded head is at this height
        e = np.zeros(n)
        for _ in range(12):
            D = np.stack([np.cos(ar) * np.cos(e), np.sin(ar) * np.cos(e), np.sin(e)], 1)
            e = np.arcsin(np.clip((z - C0[2]) / (sk.sph(D, True) + pf(D)), -.95, .95))
        return e
    e1 = end(zc + up * in_)
    P = []
    for q in np.linspace(0, 1, rows[0]):
        e = np.pi / 2 + (e1 - np.pi / 2) * q
        D = np.stack([np.cos(ar) * np.cos(e), np.sin(ar) * np.cos(e), np.sin(e)], 1)
        P.append(C0 + D * (sk.sph(D, True) + pf(D) + fz(ar, 5.0) * smooth(q, .25, 1) * (1 - in_ * .5))[:, None])
    U = np.array(P)[::-1]
    H = np.broadcast_to(hem(a) if callable(hem) else hem, a.shape).astype(float)
    r0 = np.hypot(U[0, :, 0] - sk.X, U[0, :, 1])
    a0 = np.arctan2(U[0, :, 1], U[0, :, 0] - sk.X)
    zs = np.where(np.abs(a) < w, zc - dn * in_, U[0, :, 2])
    D0 = np.stack([np.cos(ar), np.sin(ar), 0 * ar], 1)
    pd = pf(D0)
    r = np.where(np.abs(a) < w, sk.out(ar, np.clip(zs, -12.5, 12), True, True) + pd, r0)
    aa = np.where(np.abs(a) < w, ar, a0)
    Q = [np.stack([sk.X + r * np.cos(aa), r * np.sin(aa), zs], 1)]
    off0 = r - (sk.out(aa, np.clip(zs, -12.5, 12), True, True) + pd)
    for q in np.linspace(0, 1, rows[1])[1:]:
        z = zs + (H - zs) * q
        lim = np.maximum(sk.out(aa, np.clip(z, -12.5, 12), True, True) + pd * (1 + .3 * q), shoulder(aa, z) + 1.0) + off0 * (1 - smooth(q, 0, .3))
        dz = np.abs(H - zs) / rows[1]
        r = np.maximum(lim, r - hug * dz) + flare * dz
        rr = r + (fz(aa, z) + wave * np.sin(aa * 7 + seed) * q) * (.4 + .6 * q)
        Q.append(np.stack([sk.X + rr * np.cos(aa), rr * np.sin(aa), z], 1))
    Q = np.array(Q)[::-1]
    lo = sheet(Q, mat)
    if open:
        c = a[np.arange(len(lo.fs) - 1) % n]
        lo = lo.keep(~((c >= -w - 1e-6) & (c < w - 1e-6)))
    p = (sheet(U, mat) + lo).weld(.004)
    return p.solid(t, 0) if solid else p


def strap(P, w=1.2, t=.18, mat="leather #2c1a10", fit=(1, 1)):
    """a flat strap along points, lying on the head"""
    P = np.asarray(P, float)
    N = unit(P - (Skull.X, 0, 0) - np.stack([0 * P[:, 0], 0 * P[:, 0], np.clip(P[:, 2], -9, 9)], 1))
    x, y = np.array([-1, -1, -.8, .8, 1, 1]) * w / 2, np.array([0, .7, 1, 1, .7, 0]) * t
    T, S, U = frames(P, N)
    return sheet((P[:, None] + S[:, None] * x[None, :, None] + U[:, None] * y[None, :, None]).transpose(1, 0, 2), mat, wrap=False, flip=True)


def chin(start=(88, 4.6), w=0.0, r=.16, mat="wool #7a1a18", fit=(1, 1), under=(6.4, -10.6), off=.25, tie=0.0, twist=False, both=True, mid=None, seed=0):
    """chin strap (w > 0: flat leather or cloth) or cord (radius r) from (angle, height) at the hat's edge under the chin. tie: length of the hanging ends of the knot"""
    sk = skull(fit)
    a, z = start
    pts = [(a, z), (a - 3, z * .4 - .6)] + (mid or [(a - 10, -4.2), (a * .62, -7.6), (a * .36, -9.4)])
    A = np.array([sk.ring(np.array([q[0] * RAD]), np.array([q[1]]), off)[0] for q in pts])
    M = np.array([under[0], 0, under[1]])
    L = np.concatenate([A, [M], (A * (1, -1, 1))[::-1]])
    P = path(L, 44)
    if w:
        p = strap(P, w, max(.12, r), mat)
    else:
        p = rope(P, r, mat=mat) if twist else tube(P, r, 7, mat)
    if tie:
        k = [ball(r * 2.6 if not w else w * .6, mat, 10, (1, 1.2, .8)).move(M + (.3, 0, -.1))]
        for s in (-1, 1):
            q = hang(M + (.5, .2 * s, -.2), tie * (1 if s > 0 else .85), (.8, s * .7, -.4), 9, fit, .3)
            k.append(tube(q, np.linspace(r, r * .8, 9), 6, mat) if not w else ribbon(q, w * .8, .1, 1, .1, mat=mat, seed=s + seed))
        p = join([p] + k)
    return p


# ================================================================ hair, fur, feathers, tassels
def strands(P, D, L=5.0, N=None, r=.07, seg=4, fall=.3, curl=0.0, mat="fur #4a3424", seed=0, tint=None, root=.5, tip=1.15, fit=None, gap=.3, turn=.5, freq=1.3):
    """many ribbons at once (hair, wool, grass, silk threads): roots P (n,3), directions D, lengths L; N: the side they show.
    fall: how much they bend to the ground, curl: waviness (share of the length), tint: colour factor per strand; fit: kept off the head by gap"""
    global SOFT
    rng = RNG(seed)
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if DETAIL < 1 and n > 60:                                    # fewer, broader hairs
        i = np.sort(RNG(seed + 77).choice(n, max(50, int(n * DETAIL)), replace=False))
        pick = lambda x, d: np.asarray(x)[i] if x is not None and np.ndim(x) >= d and len(x) == n else x
        P, D, N, L, r, tint = P[i], pick(D, 2), pick(N, 2), pick(L, 1), pick(r, 1), pick(tint, 1)
        r, n = np.asarray(r) * (n / len(i)) ** .55, len(i)
    SOFT += n * seg * 2
    D = unit(np.broadcast_to(np.asarray(D, float), (n, 3)))
    L = np.broadcast_to(np.asarray(L, float), (n,))
    N = unit(P - C0) if N is None else np.broadcast_to(np.asarray(N, float), (n, 3))
    t = np.linspace(0, 1, seg + 1)
    d = D[:, None] * (1 - np.clip(fall * t, 0, .97))[None, :, None] + np.array([0, 0, -1.0]) * np.clip(fall * t, 0, .97)[None, :, None]
    d = unit(d)
    Q = P[:, None] + np.concatenate([np.zeros((n, 1, 3)), np.cumsum((d[:, 1:] + d[:, :-1]) / 2, 1)], 1) * (L / seg)[:, None, None]
    if curl:
        s1 = unit(np.cross(D, N) + 1e-6)
        ph, f = rng.uniform(0, 6.3, (n, 1)), freq * rng.uniform(.7, 1.3, (n, 1))
        w = np.sin(ph + 6.3 * f * t[None]) - np.sin(ph)
        w2 = np.cos(ph + 6.3 * f * t[None]) - np.cos(ph)
        Q = Q + (curl * L)[:, None, None] * t[None, :, None] ** .5 * (s1[:, None] * w[..., None] + N[:, None] * (w2 * .5)[..., None])
    if fit is not None:
        sk = skull(fit)
        a, h = np.arctan2(Q[..., 1], Q[..., 0] - sk.X), np.hypot(Q[..., 1], Q[..., 0] - sk.X)
        lim = np.maximum(sk.out(a, np.clip(Q[..., 2], -12.5, 12), False, True), shoulder(a, Q[..., 2])) + gap
        lim = np.where(Q[..., 2] > 12, 0, lim)
        k = np.where(h < lim, lim / np.maximum(h, .1), 1)
        Q[..., 0], Q[..., 1] = sk.X + (Q[..., 0] - sk.X) * k, Q[..., 1] * k
    T = unit(np.gradient(Q, axis=1))
    M = unit(N + rng.normal(0, turn, (n, 3)))
    W = unit(np.cross(T, M[:, None]) + 1e-7)
    tp = (.75 + .5 * np.sin(np.pi * t ** .7)) * (1 - t ** 3) + .06
    R = np.broadcast_to(np.asarray(r, float), (n,))[:, None, None] * tp[None, :, None]
    V = np.stack([Q - W * R, Q + W * R], 2).reshape(-1, 3)
    o = np.arange(n)[:, None, None] * 2 * (seg + 1) + np.arange(seg)[None, :, None] * 2
    F = (o + np.array([0, 1, 3, 2])).reshape(-1, 4)
    uv = np.stack(np.broadcast_arrays(np.array([0, 1, 1, 0.])[None, None] * .1, (np.arange(seg)[None, :, None] + np.array([0, 0, 1, 1.])) / seg), -1)
    p = Part(V, F, uv=np.broadcast_to(uv, (n, seg, 4, 2)).reshape(-1, 2), mat=mat)
    c = (rng.uniform(.78, 1.22, (n, 1, 1)) * (root + (tip - root) * t[None, :, None] ** .8)) * np.ones((1, 1, 3))
    if tint is not None:
        c = c * np.asarray(tint, float).reshape(n, 1, -1)
    p.at["tint"] = np.repeat(c, 2, 1).reshape(-1, 3) - 1
    return p


def pelt(P, n=5000, L=1.8, color="#4a3424", flow=(.3, .6), lift=.35, seed=0, **kw):
    """fur on any closed ring surface given as points (rows, columns, 3); it grows on the side its rows turn left to"""
    return fur(Shell(P), n, L, lift=lift, flow=flow, color=color, seed=seed, **kw)


def fur(s, n=6000, L=2.5, u0=0, u1=99, a0=0, a1=360, lift=.6, flow=(0, -1), r=.055, fall=.35, curl=.04, color="#4a3424", seed=0, seg=2, tint=None, vary=.35, **kw):
    """fur on a Shell between the heights u0 and u1. flow: direction it lies in (round, up); lift: how far it stands off; tint(a, u, rng) -> colour factors"""
    rng = RNG(seed + 5)
    a, u = s.spots(n, u0, u1, rng, a0, a1)
    P, N = s.at(a, u, -.05), s.normal(a, u)
    i, j = s._ij(a, u)
    U = unit(lut(s.U, i, j))
    S = unit(np.cross(U, N))
    D = N * lift + S * flow[0] + U * flow[1] + rng.normal(0, .22, (n, 3))
    M = N if lift < 1.2 else unit(N * .3 + np.cross(S, D))
    return strands(P, D, L * rng.uniform(1 - vary, 1 + vary, n), M, r, seg, fall, curl, "fur " + color, seed, None if tint is None else tint(a, u, rng), **kw)


def feather(L=28.0, w=4.0, bend=.12, color="#e4ddcd", tip=None, bars=None, seed=0, splits=3, down=.12, seg=13, notch=0.0, quill="#cfc3a4", lean=0.0, cup=.16, point=.35, thick=1.0):
    """a feather: quill from the origin along +z, vane along y, its front looks to +x; bend: the tip leans back (-x), lean: sideways (share of L); down: share with fluff at the base;
    tip, bars: colours of the end and of the cross bars; point: 0 round .. 1 pointed tip"""
    rng = RNG(seed + 3)
    spine = lambda s: np.stack([-bend * L * s ** 2, lean * L * s ** 1.6, L * (s - .5 * (bend ** 2 + lean ** 2) * s ** 3)], -1)
    b = .10 + down * .6                                          # bare quill
    m = "feather %s%s%s rough=.62" % (color, " tip=" + tip if tip else "", " bars=" + bars if bars else "")
    out = []
    pw = .5 - .3 * point

    def width(t):
        return w / 2 * np.clip(t / .16, 0, 1) ** .55 * np.clip((1 - t) / (.16 + .16 * point), 0, 1) ** (.5 + .3 * point) * (1 - notch * smooth(t, .45, .75))
    for sg, k in ((1, 1.12), (-1, .82)):
        cuts = np.sort(rng.integers(2, seg - 1, splits + int(rng.integers(0, 2)))) if splits else np.array([], int)
        cuts = np.unique(np.concatenate([[0], cuts, [seg]]))
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            t = np.linspace(c0, c1, c1 - c0 + 1) / seg
            gap = rng.uniform(.004, .016)
            q = np.array([0, .35, .7, 1.0])
            W = width(t)[:, None] * k * q[None]
            tt = t[:, None] + q[None] ** 1.3 * (width(t)[:, None] * .62 * k / L) + 0
            e = np.zeros(len(t))
            e[0], e[-1] = (gap if c0 else 0), (-gap if c1 < seg else 0)
            tt = np.minimum(tt + e[:, None] * q[None] ** 2, 1.0 + .012 * (1 - q))
            s = b + (1 - b) * np.clip(tt, 0, 1)
            C = spine(s)
            C[..., 1] += sg * W
            C[..., 0] += -cup * W * q + rng.uniform(-.05, .05) * W
            uv = np.stack([s, np.broadcast_to(sg * q[None], s.shape)], -1)
            out.append(sheet(C, m, False, sg < 0, uv))
    s = np.linspace(0, .97, 10)
    out.append(tube(spine(s), np.linspace(.13, .035, 10) * thick * (L / 28) ** .5, 5, "bone " + quill))
    if down:
        n = 44
        f = rng.uniform(.06, b + .10, n)
        P = spine(f)
        sd = np.where(rng.random(n) < .5, -1, 1)
        out.append(strands(P, np.stack([rng.normal(0, .5, n), sd, rng.uniform(.0, .8, n)], 1), w * rng.uniform(.30, .62, n), (1, 0, 0), .06, 4, .22, .22, "fur #e8e2d6", seed, root=.85, tip=1.1, turn=.8, freq=.9))
    return join(out)


def plume(L=26.0, w=11.0, droop=.6, n=460, color="#e9e4da", seed=0, r=.075, lean=0.0, tip=None):
    """an ostrich feather: rises along +z from the origin and nods towards +x"""
    rng = RNG(seed + 9)
    s = np.linspace(0, 1, 15)
    an = droop * 2.4 * s ** 1.6
    d = np.stack([np.sin(an), lean * s, np.cos(an)], 1)
    C = np.concatenate([[[0, 0, 0]], np.cumsum((d[1:] + d[:-1]) / 2, 0) * L / 14])
    t = np.concatenate([rng.uniform(.10, 1, n - n // 6), rng.uniform(.88, 1, n // 6)])
    P = np.stack([np.interp(t, s, C[:, k]) for k in range(3)], 1)
    T = unit(np.stack([np.interp(t, s, d[:, k]) for k in range(3)], 1))
    sd = np.where(rng.random(n) < .5, -1.0, 1.0)
    S = np.stack([0 * t, sd, 0 * t], 1)
    N = unit(np.cross(T, (0, 1.0, 0)))                           # upper side
    l = w * .5 * np.clip(t / .25, .3, 1) ** .7 * (1.05 - .30 * t) * rng.uniform(.75, 1.15, n)
    D = S * .9 + T * .75 + N * rng.normal(.12, .28, n)[:, None]
    tn = None
    if tip:
        a, b_ = np.array(mat.rgb(tip)), np.array(mat.rgb(color))
        tn = 1 + smooth(t, .55, .9)[:, None] * (a / np.maximum(b_, .01) - 1)
    q = strands(P, D, l, -N, r, 5, .62, .10, "fur " + color, seed, tn, root=.72, tip=1.12, turn=.3, freq=.45)
    return join([q, tube(C, np.linspace(.17, .05, 15), 5, "bone #b9ab8a")])


def tassel(L=6.0, r=.55, color="#8a1c1c", mat_="silk", n=80, cord=0.0, gold=None, seed=0):
    """a tassel hanging down from the origin: knot, neck and threads; cord: length of cord above it"""
    rng = RNG(seed)
    m = "%s %s" % (mat_, color)
    h = min(1.6, L * .22)
    k = lathe([(.0, 0), (r * .45, -.06), (r * .72, -h * .30), (r * .78, -h * .55), (r * .55, -h * .85), (r * .60, -h), (0, -h - .1)][::-1], 12, m)
    out = [k] + [tube(np.stack([np.cos(b) * r * .62, np.sin(b) * r * .62, 0 * b - h * .86 - .09 * i], 1), .07, 5, gold or m, closed=True) for i in range(3) for b in [np.arange(14) * 2 * np.pi / 14]]
    a, q = rng.uniform(0, 6.3, n), np.sqrt(rng.random(n))
    P = np.stack([np.cos(a) * q * r * .5, np.sin(a) * q * r * .5, 0 * a - h], 1)
    D = np.stack([np.cos(a) * q * .32, np.sin(a) * q * .32, 0 * a - 1], 1)
    out.append(strands(P, D, (L - h) * rng.uniform(.9, 1.04, n), np.stack([np.cos(a), np.sin(a), 0 * a], 1), max(.04, r * .09), 4, .35, .012, "fur " + color, seed, root=.75, tip=1.05, turn=.3))
    out.append(lathe([(r * .42, -h), (r * .55, -h - (L - h) * .5), (r * .5, -L * .93), (0, -L * .95)][::-1], 10, "fur " + color))
    if cord:
        out.append(rope([(0, 0, -.05), (0, 0, cord * .5), (0, 0, cord)], .11, mat=m))
    return join(out)


def lock(P, r=.6, n=70, mat="fur #1a1714", w=.05, seed=0, flat=1.0, ragged=.12, wave=.0, up=None, root=.6, tip=1.1, seg=None, freq=1.5):
    """a bundle of hair or threads along points P; r: its radius (number or one per point), w: half width of one strand, wave: cm"""
    global SOFT
    rng = RNG(seed + 21)
    P = np.asarray(P, float)
    m = seg + 1 if seg else len(P)
    n, w = max(24, int(n * DETAIL)), w * (n / max(24, int(n * DETAIL))) ** .55
    SOFT += n * (m - 1) * 2
    T, S, N = frames(P, up)
    a, q = rng.uniform(0, 6.3, n), np.sqrt(rng.random(n))
    end = 1 - ragged * rng.random(n) ** 1.5
    t = np.linspace(0, 1, m)[None] * end[:, None] * (len(P) - 1)
    i = np.clip(t.astype(int), 0, len(P) - 2)
    f = (t - i)[..., None]
    at = lambda X: X[i] * (1 - f) + X[i + 1] * f
    R = at(np.broadcast_to(np.asarray(r, float), (len(P),))[:, None])[..., 0]
    a = a[:, None] + rng.normal(0, .35, (n, 1)) * np.linspace(0, 1, m)
    s1 = np.sin(np.linspace(0, 1, m)[None] * 6.3 * freq * rng.uniform(.7, 1.3, (n, 1)) + rng.uniform(0, 6.3, (n, 1))) * wave
    Q = at(P) + at(S) * (np.cos(a) * q[:, None] * R + s1)[..., None] + at(N) * (np.sin(a) * q[:, None] * R * flat + s1 * .6)[..., None]
    O = at(S) * np.cos(a)[..., None] + at(N) * np.sin(a)[..., None]
    W = unit(np.cross(unit(np.gradient(Q, axis=1)), O) + 1e-7)
    tp = np.clip((1.02 - np.linspace(0, 1, m)) / .25, .1, 1)[None, :, None] * w
    V = np.stack([Q - W * tp, Q + W * tp], 2).reshape(-1, 3)
    o = np.arange(n)[:, None, None] * 2 * m + np.arange(m - 1)[None, :, None] * 2
    p = Part(V, (o + np.array([0, 1, 3, 2])).reshape(-1, 4), uv=np.tile([[0, 0], [.1, 0], [.1, 1], [0, 1.]], (n * (m - 1), 1)), mat=mat)
    c = rng.uniform(.75, 1.25, (n, 1)) * (root + (tip - root) * np.linspace(0, 1, m)[None] ** .7) * (.55 + .5 * q[:, None])
    p.at["tint"] = np.repeat(np.repeat(c, 2, 1).reshape(-1, 1), 3, 1) - 1
    return p


def boa(P, r=1.6, L=2.2, n=6000, color="#5a3a22", closed=True, flat=.7, up=None, lift=.75, seed=0, w=.04, lay=(1, 0), tint=None, fall=.25, curl=.03, seg=2, **kw):
    """a roll of fur (or wool, or down) along points: tube with hair on it. up: outward side per point; lay: direction of the hair (along the roll, round it)"""
    P = np.asarray(P, float)
    core = sweep(P, ring(10, 1), "fur " + color, scale=np.tile([[r, r * flat]], (len(P), 1)) if np.ndim(r) == 0 else np.stack([r, np.asarray(r) * flat], 1), closed=closed, up=up)
    X = core.v.reshape(len(P), 10, 3) if len(core.v) == len(P) * 10 else None
    rng = RNG(seed + 3)
    k = rng.integers(0, len(core.fs) - 1, n)
    c = np.stack([core.v[core.lv[core.fs[k] + j]] for j in range(4)], 1)
    u, v = rng.random((2, n, 1))
    p0 = (c[:, 0] * (1 - u) + c[:, 1] * u) * (1 - v) + (c[:, 3] * (1 - u) + c[:, 2] * u) * v
    N = unit(np.cross(c[:, 1] - c[:, 0], c[:, 3] - c[:, 0]))
    A, B = unit(c[:, 3] - c[:, 0] + c[:, 2] - c[:, 1]), unit(c[:, 1] - c[:, 0])
    D = N * lift + A * lay[0] + B * lay[1] + rng.normal(0, .2, (n, 3)) + .5 * noise(p0[:, None, :] + np.arange(3)[None, :, None] * 9.1, 3.0, seed)
    return core + strands(p0 - N * .06, D, L * rng.uniform(.6, 1.25, n), N, w, seg, fall, curl, "fur " + color, seed, None if tint is None else tint(p0, rng), **kw)


def aim(part, p, up, face=(1, 0, 0)):
    """sets a piece modelled along +z with its front to +x: it grows from p along up and looks towards face"""
    z = unit(up)
    x = np.asarray(face, float) - z * (np.asarray(face, float) @ z)
    x = unit(x) if np.linalg.norm(x) > 1e-5 else unit(np.cross((0, 1, 0), z))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, p
    return part.xf(m)


def horn(P, r0=1.6, r1=.2, rings=0, mat="horn #2a2018", n=26, flat=1.0, power=1.0):
    """a horn along points; rings: ridges at its base"""
    P = path(P, n)
    t = np.linspace(0, 1, n)
    r = r0 + (r1 - r0) * t ** power
    if rings:
        r = r * (1 + .07 * np.sin(t * rings * 2 * np.pi) * (1 - smooth(t, .45, .75)))
    return tube(P, r, 12, mat) if flat == 1 else sweep(P, ring(12, 1), mat, scale=np.stack([r, r * flat], 1))


def knot(p, out, size=1.4, ends=((.6, 12, 3.0), (-.5, 10, 3.0)), mat="cotton #a01c1c", fit=(1, 1), seed=0, loop=0.0, droop=.72):
    """the knot of a cloth at p, pointing outwards; ends: (sideways, length, width) of the hanging tails; loop: size of bow loops"""
    p, o = np.asarray(p, float), unit(out)
    fr = frame(o)
    a, e = np.meshgrid(np.arange(20) * np.pi / 10, np.linspace(-90, 90, 11) * RAD)
    rr = 1 + .13 * np.sin(a * 4 + 2 * np.sin(e * 2))
    B = np.stack([np.sin(e) * .62, np.cos(e) * np.cos(a) * .85 * rr, np.cos(e) * np.sin(a) * 1.0 * rr], -1) * size
    parts = [sheet(B @ fr.T + p + o * size * .35, mat)]
    for i, (sd, L, w) in enumerate(ends):
        q = hang(p + fr[:, 1] * sd * size * .7 + o * size * .25, L, o * .45 + fr[:, 1] * sd * 1.1, 15, fit, .6 + .45 * i, droop - .12)
        ww = w * smooth(np.linspace(0, 1, 15), -.35, .45) * (1 + .06 * np.sin(np.linspace(0, 5, 15) + i))
        parts.append(ribbon(q, ww, .11, 2, .22 * w / 3, q - (Skull.X, 0, 0) - np.stack([0 * q[:, 0], 0 * q[:, 0], q[:, 2]], 1), mat, seed + i))
    if loop:
        for sd in (-1, 1):
            c = p + o * size * .4
            t = np.linspace(0, 1, 15)
            b = c + fr[:, 1] * (sd * loop * np.sin(np.pi * t) ** .8 * 1.0)[:, None] + fr[:, 2] * (loop * .42 * np.sin(2 * np.pi * t))[:, None] - np.array([0, 0, .25]) * (loop * np.sin(np.pi * t))[:, None]
            parts.append(ribbon(b, size * 1.1, .1, 1, .08, np.repeat([o], 15, 0) * .2 + fr[:, 2][None] * np.cos(2 * np.pi * t)[:, None], mat, seed + 5))
    return join(parts)


# ================================================================ drawn patterns
def col(h):
    """screen colour 0-1 of '#rrggbb'"""
    h = h.lstrip("#")
    h = "".join(c * 2 for c in h) if len(h) == 3 else h
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


class Ink:
    """draws a tile of w x h cm that repeats without seams; z holds the relief (cm)"""

    def __init__(self, w, h, bg="#ffffff", px=None):
        px = px or 384 / max(w, h)
        self.w, self.h = w, h
        x, y = (np.arange(int(round(w * px))) + .5) / px, (np.arange(int(round(h * px))) + .5) / px
        self.X, self.Y = np.meshgrid(x, y)
        self.c, self.z, self.e = np.ones(self.X.shape + (3,)) * col(bg), np.zeros(self.X.shape), .7 / px

    def rel(self, x, y):
        return (self.X - x + self.w / 2) % self.w - self.w / 2, (self.Y - y + self.h / 2) % self.h - self.h / 2

    def put(self, d, c, z=0.0, soft=0.0):
        """fills where the distance d is below 0"""
        m = np.clip(.5 - d / (2 * self.e + soft), 0, 1)
        if c is not None:
            self.c += (col(c) - self.c) * m[..., None]
        if z:
            self.z = np.where(m > 0, self.z + (z * np.clip(-d / max(abs(z) * 1.5, self.e), 0, 1) ** .5), self.z)
        return self

    def disc(self, x, y, r, c, z=0.0, ry=None, turn=0.0):
        u, v = self.rel(x, y)
        k, s = math.cos(turn * RAD), math.sin(turn * RAD)
        p, q = u * k + v * s, v * k - u * s
        ry = ry or r
        g = np.hypot(p / r, q / ry)
        return self.put((g - 1) * min(r, ry), c, z)

    def ring(self, x, y, r, t, c, z=0.0):
        return self.put(np.abs(np.hypot(*self.rel(x, y)) - r) - t / 2, c, z)

    def line(self, pts, t, c, z=0.0, closed=False):
        """stroke through points; t: width, a number or one per point"""
        P = np.asarray(pts, float)
        P = np.concatenate([P, P[:1]]) if closed else P
        T = np.broadcast_to(np.asarray(t, float), (len(P),)) / 2
        best = np.full(self.X.shape, 1e3)
        for a, b, r0, r1 in zip(P[:-1], P[1:], T[:-1], T[1:]):
            u, v = self.rel(*(a + b) / 2)
            d = (b - a)
            k = np.clip(((u + d[0] / 2) * d[0] + (v + d[1] / 2) * d[1]) / max(d @ d, 1e-9), 0, 1)
            best = np.minimum(best, np.hypot(u + d[0] / 2 - k * d[0], v + d[1] / 2 - k * d[1]) - r0 - (r1 - r0) * k)
        return self.put(best, c, z)

    def poly(self, pts, c, z=0.0):
        P = np.asarray(pts, float)
        m = P.mean(0)
        u, v = self.rel(*m)
        P = P - m
        d, sg = np.full(self.X.shape, 1e9), np.ones(self.X.shape)
        for a, b in zip(P, np.roll(P, 1, 0)):
            e = b - a
            wx, wy = u - a[0], v - a[1]
            k = np.clip((wx * e[0] + wy * e[1]) / max(e @ e, 1e-9), 0, 1)
            d = np.minimum(d, (wx - e[0] * k) ** 2 + (wy - e[1] * k) ** 2)
            c1, c2, c3 = v >= a[1], v < b[1], e[0] * wy > e[1] * wx
            sg = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -sg, sg)
        return self.put(sg * np.sqrt(d), c, z)

    def bands(self, rows, axis="y"):
        """stripes: [(colour, width), ...] repeated over the whole tile"""
        T = self.Y if axis == "y" else self.X
        L = self.h if axis == "y" else self.w
        q = np.cumsum([0] + [w for _, w in rows]) / sum(w for _, w in rows) * L
        for (c, _), a, b in zip(rows, q[:-1], q[1:]):
            self.put(np.abs(T - (a + b) / 2) - (b - a) / 2, c)
        return self


t0 = lambda w, h: Ink(w, h, px=90)


def spiral(x, y, r, turns=1.4, a0=0.0, hand=1, n=26):
    t = np.linspace(0, 1, n)
    a = a0 * RAD + hand * t * turns * 2 * np.pi
    return np.stack([x + r * (1 - t * .82) * np.cos(a), y + r * (1 - t * .82) * np.sin(a)], 1)


def pattern(name, c, size=1.0):
    """tile for a pattern name and its colours -> Ink"""
    def k(i, d):
        pal[i] = c[i] if len(c) > i else d
        return pal[i]
    pal = {}
    t = _pattern(name, c, k)
    t.pal = pal
    return t


def _pattern(name, c, k):
    if name == "stripes":                                        # lengthwise stripes: colour:width pairs
        rows = [(q.split(":")[0], float(q.split(":")[1]) if ":" in q else 1) for q in c]
        w = sum(r[1] for r in rows)
        return Ink(w / 4, w, px=max(16, 256 / w)).bands(rows)
    if name == "bars":                                           # the same across the cloth
        rows = [(q.split(":")[0], float(q.split(":")[1]) if ":" in q else 1) for q in c]
        w = sum(r[1] for r in rows)
        return Ink(w, w / 4, px=max(16, 256 / w)).bands(rows, "x")
    if name == "check":                                          # woven squares (khan ran, gingham)
        a, b = col(k(0, "#ffffff")), col(k(1, "#202020"))
        t = Ink(3, 3, px=96)
        f = (np.clip((np.abs(t.X - .75) - .75) / -.03, 0, 1) + np.clip((np.abs(t.Y - .75) - .75) / -.03, 0, 1)) / 2
        t.c = a + (b - a) * f[..., None]
        return t
    if name == "plaid":                                          # wide squares with thin lines
        t = Ink(6, 6, k(0, "#7a2020"), px=48)
        for q, ax in ((t.X, 0), (t.Y, 1)):
            for m, w, c_ in ((1.5, 1.4, k(1, "#e8e0cc")), (4.4, .25, k(2, "#20242c")), (3.4, .2, k(1, "#e8e0cc"))):
                t.c += (col(c_) - t.c) * (np.abs(q - m) < w / 2)[..., None] * .55
        return t
    if name == "keffiyeh":                                       # fish-net squares
        t = Ink(2.4, 2.4, k(0, "#ece6da"), px=110)
        for i in range(2):
            for j in range(2):
                x, y = .6 + i * 1.2, .6 + j * 1.2
                t.line([(x - .42, y - .42), (x + .42, y + .42)], .17, k(1, "#201c1c"))
                t.line([(x - .42, y + .42), (x + .42, y - .42)], .17, k(1, "#201c1c"))
                t.disc(x + .6, y + .6, .12, k(1, "#201c1c"))
        return t
    if name == "dots":                                           # tie-dyed dots
        t = Ink(5.6, 5.6, k(0, "#a02418"), px=70)
        for i in range(4):
            for j in range(4):
                x, y = (i + .5) * 1.4, (j + .5) * 1.4
                t.ring(x, y, .24 if (i + j) % 2 else .12, .11, k(1 + (i * 3 + j) % max(1, len(c) - 1), "#f2dfae"))
        return t
    if name == "kawung":                                         # Javanese batik: four oval petals
        t = Ink(3.6, 3.6, k(0, "#241a18"), px=100)
        for i in range(2):
            for j in range(2):
                x, y = .9 + i * 1.8, .9 + j * 1.8
                for q in (45, 135, 225, 315):
                    u, v = x + .62 * math.cos(q * RAD), y + .62 * math.sin(q * RAD)
                    t.disc(u, v, .60, k(1, "#e0cfa6"), ry=.33, turn=q)
                    t.disc(u, v, .36, k(2, "#7a4a26"), ry=.09, turn=q)
                t.disc(x + .9, y + .9, .13, k(1, "#e0cfa6"))
        return t
    if name == "parang":                                         # diagonal rows of blades
        t = Ink(5, 5, k(0, "#2a1c18"), px=76)
        for i in range(-1, 6):
            for j in range(2):
                o = np.array([i * 1.0 + j * 2.5, i * 1.0 - 0 * j])
                s_ = path([o + (0, -.15), o + (.45, .1), o + (.55, .6), o + (1.0, .8), o + (1.45, 1.35)], 16)
                t.line(s_, np.linspace(.55, .2, 16), k(1, "#dcc79a"))
                t.line(s_[2:12], .10, k(2, "#7a4a26"))
        for j in range(2):
            t.line([(j * 2.5 - 2.6 + 2, -2.6), (j * 2.5 + 2.6 + 2, 2.6)], .12, k(1, "#dcc79a"))
        return t
    if name == "batik":                                          # leaves and tendrils (semen)
        rng = RNG(4)
        t = Ink(8, 8, k(0, "#1f2436"), px=52)
        for i in range(4):
            for j in range(4):
                x, y = (i + .5) * 2 + rng.uniform(-.3, .3), (j + .5) * 2 + rng.uniform(-.3, .3)
                q = rng.uniform(0, 360)
                t.line(spiral(x, y, .85, 1.1, q, 1 if (i + j) % 2 else -1), np.linspace(.2, .08, 26), k(1, "#d9c496"))
                for l in range(4):
                    b = q + l * 80
                    t.disc(x + .75 * math.cos(b * RAD), y + .75 * math.sin(b * RAD), .42, k(1, "#d9c496") if l % 2 else k(2, "#8a5428"), ry=.17, turn=b + 40)
                t.disc(x, y, .16, k(2, "#8a5428"))
        for _ in range(120):
            t.disc(rng.uniform(0, 8), rng.uniform(0, 8), .06, k(1, "#d9c496"))
        return t
    if name == "arabesque":                                      # scrolling vine with leaves: relief or inlay
        t = Ink(6, 3, k(0, "#000000"), px=64)
        f = k(1, "#ffffff")
        for i in range(2):
            x, h = 1.5 + 3 * i, 1 if i % 2 else -1
            t.line(spiral(x, 1.5, 1.05, 1.25, 180, h), np.linspace(.20, .11, 26), f, .03)
            t.line(path([(x - 1.5, 1.5), (x - 1.0, 1.5 + h * .75), (x, 1.5 + h * 1.15), (x + 1.0, 1.5 + h * .75), (x + 1.5, 1.5)], 20), .17, f, .03)
            for q in range(5):
                b = q * 72 + 20
                t.disc(x + .33 * math.cos(b * RAD), 1.5 + .33 * math.sin(b * RAD), .20, f, .03, .11, b)
            for u, v, b in ((x - .75, 1.5 + h * 1.1, 50 * h), (x + .75, 1.5 + h * 1.1, -50 * h), (x - .2, 1.5 - h * 1.2, 20), (x + 1.35, 1.5 - h * .75, 70)):
                t.disc(u, v, .34, f, .03, .13, b)
        return t
    if name == "flowers":                                        # rows of blossoms (brocade, embroidery)
        t = Ink(4, 4, k(0, "#7a1420"), px=90)
        for i, (x, y) in enumerate(((1, 1), (3, 3))):
            for q in range(6):
                b = q * 60
                t.disc(x + .5 * math.cos(b * RAD), y + .5 * math.sin(b * RAD), .34, k(1, "#d9ac4a"), .04, .2, b)
            t.disc(x, y, .22, k(2, "#f0e0b0"), .05)
            t.line(path([(x + .7, y + .7), (x + 1.3, y + .6), (x + 1.4, y + 1.3)], 8), .1, k(1, "#d9ac4a"), .03)
        for x, y in ((1, 3), (3, 1)):
            t.poly([(x - .45, y), (x, y - .7), (x + .45, y), (x, y + .7)], k(2, "#f0e0b0"), .03).disc(x, y, .2, k(0, "#7a1420"))
        return t
    if name == "boteh":                                          # Kashmir shawl drops
        t = Ink(5, 6, k(0, "#8a1c20"), px=64)
        for x, y, h in ((1.25, 1.6, 1), (3.75, 4.6, -1)):
            b = path([(x, y - 1.1), (x + .85 * h, y - .3), (x + .7 * h, y + .7), (x, y + 1.0), (x - .3 * h, y + 1.45), (x - .75 * h, y + 1.2), (x - .5 * h, y + .4), (x - .75 * h, y - .4)], 30, True)
            t.poly(b, k(1, "#e2c27a")).poly((b - (x, y)) * .72 + (x, y - .05), k(2, "#1f4a4a")).disc(x + .05 * h, y - .3, .28, k(1, "#e2c27a"))
            for q in range(7):
                t.disc(*b[q * 4], .13, k(3, "#e8dcc0"))
        return t
    if name == "knit":                                           # Andean cap: rows of small figures
        rows = ["................", "#...#...#...#...", ".#.#.#.#.#.#.#.#", "..#...#...#...#.", "----------------", "................", "..oo......oo....", "..o.......o.....", "..oooooo..oooooo", "..oooooo..oooooo", "..o....o..o....o", "..o....o..o....o",
                "................", "----------------", "x..x..x..x..x..x", ".xx.xx.xx.xx.xx.", "x..x..x..x..x..x", "----------------"]
        t = Ink(6.4, 7.2, k(0, "#8a1f24"), px=60)
        m = {"#": k(1, "#e9dcc0"), "-": k(2, "#e0a030"), "o": k(1, "#e9dcc0"), "x": k(3, "#1f5a4a")}
        for j, r in enumerate(rows):
            for i, q in enumerate(r):
                if q in m:
                    t.put(np.maximum(np.abs(t.rel((i + .5) * .4, 0)[0]) - .2, np.abs(t.rel(0, 7.2 - (j + .5) * .4)[1]) - .2), m[q])
        t.z = .035 * np.abs(np.sin(t.X / .4 * np.pi * 2)) * (.6 + .4 * np.sin(t.Y / .4 * np.pi * 2 + np.abs(np.sin(t.X / .4 * np.pi * 2)) * 2))
        return t
    if name == "beads":                                          # Plains lane-stitch: stepped triangles
        t = Ink(6, 3, k(0, "#ece8de"), px=72)
        g = .16
        gx, gy = (np.floor(t.X / g) + .5) * g, (np.floor(t.Y / g) + .5) * g
        d = np.abs(gx - 1.5) + (gy) * .5
        t.c[d < 1.35] = col(k(1, "#2a5a9a"))
        t.c[np.abs(gx - 1.5) + gy * .5 < .75] = col(k(2, "#b0281e"))
        d2 = np.abs(gx - 4.5) + (3 - gy) * .5
        t.c[d2 < 1.35] = col(k(1, "#2a5a9a"))
        t.c[d2 < .75] = col(k(3, "#e0b030"))
        r = np.hypot((t.X - gx) / g, (t.Y - gy) / g)
        t.z = .07 * np.sqrt(np.clip(1 - (r / .55) ** 2, 0, 1))
        t.c *= np.clip(1.25 - r * .9, .35, 1)[..., None]
        return t
    if name == "kofia":                                          # eyelets and stitched figures, white on white
        t = Ink(4.8, 4.0, k(0, "#ece6d8"), px=80)
        f, g = k(1, "#d6c9a6"), k(2, "#4a3a2c")
        for i in range(3):
            x = .8 + i * 1.6
            t.poly([(x - .7, 1.0), (x, .35), (x + .7, 1.0), (x, 1.65)], f, .05).poly([(x - .36, 1.0), (x, .66), (x + .36, 1.0), (x, 1.34)], k(0, "#ece6d8"), .03).disc(x, 1.0, .1, g, -.05)
            for q in range(4):
                t.disc(x + .8 + .25 * math.cos(q * 90 * RAD), 1.0 + .25 * math.sin(q * 90 * RAD), .08, g, -.05)
            t.line([(x - .8, 2.5), (x - .4, 3.1), (x, 2.5), (x + .4, 3.1), (x + .8, 2.5)], .16, f, .05)
            t.disc(x, 3.15, .09, g, -.05).disc(x + .8, 3.15, .09, g, -.05)
        for y in (2.0, 3.7):
            t.line([(0, y), (2.4, y), (4.8, y)], .12, f, .05)
        return t
    if name == "ramhorn":                                        # Kazakh felt ornament
        t = Ink(6, 5, k(0, "#ece6d8"), px=64)
        f = k(1, "#1c1a1c")
        for x, y, h in ((1.5, 1.25, 1), (4.5, 1.25, 1), (3.0, 3.75, 1), (0, 3.75, 1)):
            for g in (-1, 1):
                t.line(np.concatenate([[(x, y - .9 * h), (x, y)], spiral(x + g * .72, y + .30 * h, .70, .95, 180 if g > 0 else 0, -g * h)]), .27, f)
            t.poly([(x - .3, y - .95), (x, y - 1.3), (x + .3, y - .95), (x, y - .6)], f)
        return t
    if name == "tiger":
        rng = RNG(2)
        t = Ink(12, 12, k(0, "#c98a2c"), px=32)
        for i in range(26):
            x, y = rng.uniform(0, 12, 2)
            L = rng.uniform(1.6, 3.2)
            q = path([(x - L, y + rng.uniform(-.4, .4)), (x, y + rng.uniform(-.5, .5)), (x + L, y + rng.uniform(-.4, .4))], 12)
            t.line(q, np.sin(np.linspace(.05, np.pi - .05, 12)) * rng.uniform(.5, .95), k(1, "#1d1512"))
        return t
    if name == "leopard":
        rng = RNG(5)
        t = Ink(12, 12, k(0, "#b98a4c"), px=40)
        for i in range(6):
            for j in range(6):
                x, y = i * 2 + (j % 2) + rng.uniform(-.35, .35), j * 2 + 1 + rng.uniform(-.35, .35)
                t.disc(x, y, .62, k(2, "#94612c"))
                for q in np.arange(5) * 72 + rng.uniform(0, 72):
                    t.disc(x + .66 * math.cos(q * RAD), y + .66 * math.sin(q * RAD), rng.uniform(.26, .40), k(1, "#1c1410"), ry=.20, turn=q + 90)
        return t
    if name == "beadwork":                                       # bands of triangles and lozenges in glass beads
        t = Ink(5.0, 4.5, k(0, "#e8e4d8"), px=80)
        g = .19
        gx, gy = (np.floor(t.X / g) + .5) * g, (np.floor(t.Y / g) + .5) * g
        zig = np.abs((gx / 1.25) % 2 - 1) * 1.5
        for m_, c_ in ((gy < 1.5 - zig, k(1, "#1f3f8f")), ((gy > 1.5) & (gy < 1.9), k(2, "#a3201c")), ((gy > 2.0) & (np.abs((gx / 1.25) % 2 - 1) * 1.25 + np.abs(gy - 3.15) < 1.0), k(3, "#17171c")), ((gy > 2.0) & (np.abs((gx / 1.25) % 2 - 1) * 1.25 + np.abs(gy - 3.15) < .5), k(2, "#a3201c")), (gy > 4.25, k(1, "#1f3f8f"))):
            t.c[m_] = col(c_)
        r = np.hypot((t.X - gx) / g, (t.Y - gy) / g)
        t.z = .08 * np.sqrt(np.clip(1 - (r / .55) ** 2, 0, 1))
        t.c *= np.clip(1.25 - r * .9, .35, 1)[..., None]
        return t
    if name == "patch":                                          # quilted patchwork of triangles
        t = Ink(12, 12, k(0, "#a3251c"), px=36)
        for i in range(4):
            for j in range(4):
                x, y = i * 3 + 1.5, j * 3 + 1.5
                a_, b_ = k(1 + (i + j) % 3, ("#d9a53a", "#e8dcc0", "#20242c")[(i + j) % 3]), k(0, "#a3251c")
                t.poly([(x - 1.4, y - 1.4), (x + 1.4, y - 1.4), (x - 1.4, y + 1.4)] if (i + 2 * j) % 2 else [(x + 1.4, y - 1.4), (x + 1.4, y + 1.4), (x - 1.4, y + 1.4)], a_)
                t.poly([(x - .45, y), (x, y - .45), (x + .45, y), (x, y + .45)], k(1 + (i + j + 1) % 3, "#e8dcc0"))
        t.z = .10 * (np.abs(np.sin(t.X / 1.5 * np.pi)) * np.abs(np.sin(t.Y / 1.5 * np.pi))) ** .4
        return t
    if name == "lace":                                           # silk cords side by side (Japanese armour): colour, second colour, how many of each
        g = .42
        t = t0(8.4, 3.2)
        i = np.floor(t.X / g).astype(int)
        u, v = t.X / g - i - .5, ((t.Y / .4 + np.abs(t.X / g - i - .5) * .9) % 1) - .5
        t.c = np.where((i % 5 == 4)[..., None], col(k(1, "#e8dcc0")), col(k(0, "#9c1c1c"))) * (.55 + .5 * np.sqrt(np.clip(1 - (2 * u) ** 2, 0, 1)) - .25 * (np.abs(v) > .38))[..., None]
        t.z = .09 * np.sqrt(np.clip(1 - (2 * u) ** 2, 0, 1)) - .02 * (np.abs(v) > .38)
        return t
    if name == "scarf":                                          # small checks with stripes (khan ran)
        t = Ink(4, 4, k(0, "#e9e4d8"), px=80)
        for q in (t.X, t.Y):
            for m_ in np.arange(.25, 4, .5):
                t.c += (col(k(1, "#1a1a20")) - t.c) * (np.abs(q - m_) < .125)[..., None] * .62
        return t
    if name == "wave":                                           # Japanese indigo cloth: overlapping circles
        t = Ink(4, 2, k(0, "#20305a"), px=90)
        for j in range(5, -2, -1):
            for i in range(-1, 4):
                x, y = i * 1.0 * 2 + (j % 2), j * .5
                d = np.hypot(*(t.X - x, t.Y - y))
                m_ = d < 1
                t.c[m_] = col(k(0, "#20305a"))
                for r_ in (.95, .65, .35):
                    t.c[np.abs(d - r_) < .07] = col(k(1, "#e8e6de"))
        return t
    if name == "taniko":                                         # Maori border: triangles
        t = Ink(4, 4, k(0, "#17141a"), px=64)
        g = .16
        x, y = np.abs(t.X % 2 - 1), (np.floor(t.Y / g) + .5) * g
        w_, r_ = col(k(1, "#e9e2d0")), col(k(2, "#9c261c"))
        t.c[(y > .25) & (y < 1.85) & (x < (1.85 - y) * .62)] = w_
        t.c[(y > .25) & (y < 1.85) & (1 - x < (y - .35) * .55)] = r_
        t.c[(y > 2.15) & (y < 3.75) & (x < (y - 2.15) * .62)] = r_
        t.c[(y > 2.15) & (y < 3.75) & (1 - x < (3.65 - y) * .55)] = w_
        t.z = .03 * np.abs(np.sin(t.X / g * np.pi)) + .02 * np.abs(np.sin(t.Y / g * np.pi))
        return t
    if name == "steps":                                          # stepped lozenges (Mapuche, Andes)
        t = Ink(6, 6, k(0, "#9c241c"), px=60)
        g = .5
        x, y = np.abs(np.floor(np.abs(t.X - 3) / g) * g), np.abs(np.floor(np.abs(t.Y - 3) / g) * g)
        d = x + y
        for lim, c_ in ((2.6, k(1, "#e6dcc2")), (2.1, k(2, "#1b181c")), (1.1, k(1, "#e6dcc2")), (.6, k(0, "#9c241c"))):
            t.c[d < lim] = col(c_)
        t.c[(d > 4.4)] = col(k(2, "#1b181c"))
        t.z = .03 * np.abs(np.sin(t.X * 9)) * np.abs(np.sin(t.Y * 14))
        return t
    if name == "tocapu":                                         # Inca chequer of small figures
        c_ = [k(0, "#9c2a1c"), k(1, "#e6d6ae"), k(2, "#1b1a20"), k(3, "#d59a2c")]
        t = Ink(12, 12, c_[0], px=40)
        for i in range(4):
            for j in range(4):
                q = (i * 3 + j * 5 + i * j) % 7
                f, h = c_[(i + j) % 4], c_[(i + j + 1 + q % 3) % 4]
                X, Y = t.X - i * 3 - 1.5, t.Y - j * 3 - 1.5
                m = np.maximum(np.abs(X), np.abs(Y))
                t.c[m < 1.5] = col(f)
                w = [np.abs(m - .85) < .2, (np.abs(X) < .28) | (np.abs(Y) < .28), np.abs(np.abs(X) - np.abs(Y)) < .25, (X * Y > 0), np.abs(np.floor(np.abs(X) / .4) + np.floor(np.abs(Y) / .4) - 2) < .6, m < .6, (np.floor((X + 1.5) / .75) + np.floor((Y + 1.5) / .75)) % 2 < 1][q]
                t.c[w & (m < 1.25)] = col(h)
                t.c[(m > 1.40) & (m < 1.5)] = col(c_[2])
        t.z = .03 * np.abs(np.sin(t.X * 10)) * np.abs(np.sin(t.Y * 16))
        return t
    if name == "net":                                            # knotted raffia (mpu), raised lozenges and bars
        t = Ink(4, 4, k(0, "#b99a5c"), px=80)
        d = np.abs(t.rel(2, 2)[0]) + np.abs(t.rel(2, 2)[1])
        t.z = .09 * (np.abs(((d / .5) % 1) - .5) < .27) + .02 * np.sin(t.X * 31) * np.sin(t.Y * 31)
        t.c *= (.72 + .28 * (np.abs(((d / .5) % 1) - .5) < .27))[..., None]
        return t
    raise ValueError("unknown pattern '%s'" % name)


def basket(kind, c):
    """woven straw, bamboo, cane or leaf as a tile with relief"""
    a, b = col(c), col(c) * .30
    if kind == "twill":                                          # bamboo strips over two, under two
        t = Ink(3.2, 3.2, px=100)
        g = .4
        i, j = np.floor(t.X / g).astype(int), np.floor(t.Y / g).astype(int)
        over = (i + j) % 4 < 2
        u, v = t.X / g - i - .5, t.Y / g - j - .5
        q = np.where(over, v, u)
        t.z = np.where(over, .05, .02) + .05 * np.sqrt(np.clip(1 - (q / .5) ** 2, 0, 1))
        h = noise(np.stack([np.where(over, j, i + 40) * 1.0, 0 * t.X], -1), .9, 3) * .18
        t.c = a * (1 + h)[..., None] * np.clip(1.3 - 1.5 * np.abs(q)[..., None], .35, 1)
    elif kind == "coil":                                         # sewn or twined rows, spruce root
        t = Ink(2.4, 1.2, px=130)
        g, f = .24, .15
        j = np.floor(t.Y / g)
        u = (t.X / f + .5 * (j % 2)) % 1 - .5
        v = t.Y / g - j - .5
        t.z = .06 * np.sqrt(np.clip(1 - (u / .5) ** 2 * .8 - (v / .5) ** 2, 0, 1))
        t.c = a * (.55 + .5 * np.sqrt(np.clip(1 - (u / .5) ** 2 * .8 - (v / .5) ** 2, 0, 1)))[..., None]
    elif kind == "braid":                                        # plaited straw braid, sewn in rows of .8 cm (v)
        t = Ink(1.6, .8, px=200)
        v = t.Y / .8
        w = np.abs(((t.X / .4 + np.where(v < .5, 1, -1) * v * 2) % 1) - .5)
        t.z = .05 * np.sqrt(np.clip(1 - (2 * w) ** 2, 0, 1)) + .07 * np.sin(np.pi * v) ** .5
        t.c = a * (.62 + .42 * np.sqrt(np.clip(1 - (2 * w) ** 2, 0, 1)))[..., None] * np.clip(np.sin(np.pi * v) * 3, .35, 1)[..., None]
    elif kind == "leaf":                                         # smooth palm leaves, ribs running up (v)
        t = Ink(4.8, 6, px=64)
        i = np.floor(t.X / 1.6)
        u = t.X / 1.6 - i
        n = noise(np.stack([t.X * 9 % 43.2, t.Y * .35], -1), 1.0, 5)
        t.z = .04 * u + .012 * n
        t.c = a * (.86 + .16 * n + .10 * (i % 2))[..., None] * np.where(u < .05, .5, 1)[..., None]
    else:                                                        # "open": six-sided cane mesh
        t = Ink(2.0, 2.0 * 3 ** .5, "#1a1410", px=100)
        for q, s_ in ((0, 1), (60, 1), (120, 1)):
            n = np.array([-math.sin(q * RAD), math.cos(q * RAD)])
            for o in np.arange(-4, 8) * 3 ** .5 / 1.0 / 2 * 1.0:
                d = np.abs((t.X * n[0] + t.Y * n[1]) - o) - .17
                t.put(d, c, .05)
    return t


@functools.lru_cache(4)
def mail_tile():
    """riveted rings, four in one: height and how much is metal"""
    nx, ny = 128, 128
    X, Y = np.meshgrid((np.arange(nx) + .5) / nx, (np.arange(ny) + .5) / ny)
    Z = np.full(X.shape, -1.0)
    for j in range(-2, 5):
        for i in range(-1, 3):
            u, v = X - i - .5 * (j % 2), Y - j * .5
            q = (np.hypot(u * .96, v * 1.04) - .46) / .115
            h = np.where(np.abs(q) < 1, .115 * np.sqrt(np.clip(1 - q * q, 0, 1)) + (.42 if j % 2 else -.42) * v, -1)
            h += .05 * (np.hypot(u - .30, v - .33) < .10) * (np.abs(q) < 1)          # rivet
            Z = np.maximum(Z, h)
    return Z, (Z > -.9).astype(float)


@functools.lru_cache(4)
def curl_tile(n=384, k=26, seed=3):
    """worm-like curls of a lamb's fleece (tile), k across: short, bent, of different thickness"""
    f = np.fft.fftfreq(n) * n
    q = np.hypot(f[:, None], f[None])
    g = lambda z, F: np.real(np.fft.ifft2(np.fft.fft2(z) * F))
    rng = RNG(seed)
    out = []
    for kk in (k, k * .72):
        z = rng.normal(0, 1, (n, n))
        F = np.exp(-((q - kk) / (kk * .30)) ** 2)
        for _ in range(5):
            z = np.tanh(g(z, F) / g(z, F).std() * 1.5)
        out.append(g(z, np.exp(-(q / (kk * 3)) ** 2)))
    m = g(rng.normal(0, 1, (n, n)), np.exp(-(q / 6) ** 2))
    m = np.clip(m / m.std() * .8 + .5, 0, 1)
    z = out[0] * m + out[1] * (1 - m)
    z = z / np.abs(z).max() + .28 * g(rng.normal(0, 1, (n, n)), np.exp(-((q - 60) / 25) ** 2)) * 8
    z = np.clip(z, -1.1, 1.1)
    return (z - z.min()) / np.ptp(z)


# ================================================================ own materials, by description like those of mat.py
def picture(name, rgb_, soft=True):
    """numpy picture (h, w, 1 or 3; first row at the bottom) -> Blender image"""
    old = bpy.data.images.get(name)
    if old:
        return old
    h, w = rgb_.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=False)
    q = np.ones((h, w, 4), np.float32)
    q[..., :3] = np.clip(rgb_ if rgb_.ndim == 3 else rgb_[..., None], 0, 1)
    im.pixels.foreach_set(q.ravel())
    im.pack()
    return im


def tex(n, im, size, raw=False, turn=0.0, vec=None):
    """image on the uv; size: width and height of the tile in cm (None: uv is a share)"""
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image = im
    if raw:
        im.colorspace_settings.name = "Non-Color"
    n.t.links.new(vec if vec is not None else n.uv((1 / (size[0] * CM), 1 / (size[1] * CM)) if size else 1.0, turn), t.inputs[0])
    return t.outputs[0]


def m_cloth(name, c="#cfc4a8", kind="linen", pat=None, size=1.0, pleat=0.0, turn=0.0, wear=.25, dirt=.2, seed=0, rough=None, raised=1.0, dark=1.0, gold=None, **kw):
    """cloth with a fine weave. pat=name,#colour,#colour... draws a pattern (size: its scale), pleat: fine gathers along the strip, gold=n: colour n of the pattern is metal thread"""
    r, sheen, fuzz, th = dict(linen=(.85, .12, .30, .020), cotton=(.85, .15, .25, .015), muslin=(.8, .15, .2, .013), wool=(.95, .45, .5, .026), silk=(.38, .3, .08, .010), satin=(.28, .4, .05, .008), felt=(.97, .45, .8, 0), velvet=(.8, 1.0, .3, 0), canvas=(.9, .1, .3, .034))[kind]
    n = mat.Net(name)
    ht = None
    if pat:
        q = pat.split(",")
        t = pattern(q[0], q[1:])
        sz = (t.w * size, t.h * size)
        b = tex(n, picture("hg_" + pat, t.c), sz, turn=turn)
        if np.ptp(t.z) > 0:
            ht = tex(n, picture("hz_" + pat, (t.z - t.z.min()) / np.ptp(t.z)), sz, True, turn), np.ptp(t.z) * CM
    else:
        b = mat.rgb(c) + (1,)
    mul = lambda x, f, k: n.mix(f, x, tuple(k) if hasattr(k, "__len__") else (k,) * 3, "MULTIPLY")
    co = n.mix(1.0, b, (.9 * dark,) * 3, "MULTIPLY")
    co = mul(co, n.ramp(n.noise(.6, 4, .6, seed=seed), .3, .7), .80)
    co = mul(co, n.math("MULTIPLY", n.ramp(n.noise(11, 4, .7, seed=seed + 1), .4, .75), .35), .68)
    if wear:
        co = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear), co, (.55, .5, .42), "SCREEN")
    co = mul(co, n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .7), .42)
    if dirt:
        z = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("rest"))
        co = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.9, 5, .7, seed=seed + 7), .48, .78), dirt * .8), co, mat.rgb("#6d5a42"))
    nm = None
    if th:
        w = n.math("MULTIPLY", n.wave(.314 / th, n.uv(1.0), "X", .4), n.wave(.314 / th, n.uv(1.0), "Y", .4))
        nm = n.bump(w, .22, th * .35)
        co = mul(co, n.math("MULTIPLY", n.math("SUBTRACT", 1, w), .22), .6)
    nm = n.bump(n.noise(75, 3, .7, seed=seed), .30 * fuzz, .014, nm)
    if pleat:
        g = n.noise(1.0, 3, .55, vec=n.uv((1.1, 26)), dist=.5)
        nm = n.bump(g, .55, .035 * pleat, nm)
        co = mul(co, n.math("MULTIPLY", n.ramp(g, .52, .30), .35 * min(1, pleat)), .55)
    nm = n.bump(n.noise(2.6, 5, .55, dist=.7, seed=seed + 5), .25 if kind not in ("silk", "satin") else .15, .08, nm)
    if ht:
        nm = n.bump(ht[0], .9 * raised, ht[1] * 1.6, nm)
    ro, me = r if rough is None else rough, 0.0
    if gold and pat:
        g = np.abs(t.c - col(t.pal.get(int(gold)) or q[1 + int(gold)])).sum(-1) < .22
        me = tex(n, picture("hm_" + pat, g.astype(float)), sz, True, turn)
        ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", me, ro - .33))
    return n.finish(co, ro, me, nm, Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Sheen_Tint=(.8, .78, .75, 1), Specular_IOR_Level=.25 if kind not in ("silk", "satin") else .55)


def m_fur(name, c="#4a3424", rough=.62, sheen=.35, grey=0.0, **kw):
    n = mat.Net(name)
    c = mat.rgb(c)
    a = n.noise(1.3, 4, .6)
    co = n.mix(n.ramp(a, .3, .7), mat.shade(c, .78), mat.shade(c, 1.18))
    return n.finish(co, rough, 0, None, Sheen_Weight=sheen * .5, Sheen_Roughness=.4, Specular_IOR_Level=.35)


def m_mail(name, c="#8d8b86", size=.85, brass=0.0, rough=.36, **kw):
    """riveted rings; size: ring distance in cm"""
    n = mat.Net(name)
    Z, M = mail_tile()
    sz = (size, size)
    h = tex(n, picture("hg_mail_z", np.clip((Z + .35) / .8, 0, 1)), sz, True)
    m = tex(n, picture("hg_mail_m", M), sz, True)
    co = n.mix(n.ramp(n.noise(2.0, 5, .7), .4, .75), mat.rgb(c), mat.rgb("#4c4238"))
    co = n.mix(n.math("MULTIPLY", n.ramp(h, .75, .25), .75), co, (.02, .018, .015))
    co = n.mix(m, (.012, .010, .009), co)
    return n.finish(co, n.math("SUBTRACT", 1, n.math("MULTIPLY", m, 1 - rough)), m, n.bump(h, 1.0, .055 * size))


def m_basket(name, c="#c2a266", kind="twill", size=1.0, rough=.7, lacquer=0.0, dirt=.25, turn=0.0, paint=None, relief=1.0, **kw):
    """straw, bamboo, cane or leaf: kind = twill coil braid leaf open; lacquer: gloss coat; paint=raven or whale[,black,red,blue]: formline painting (see paintable)"""
    n = mat.Net(name)
    t = basket(kind, c)
    sz = (t.w * size, t.h * size)
    co = tex(n, picture("hg_basket_%s_%s" % (kind, c), t.c), sz, turn=turn)
    h = tex(n, picture("hg_basket_z_%s" % kind, (t.z - t.z.min()) / np.ptp(t.z)), sz, True, turn)
    co = n.mix(n.ramp(n.noise(.9, 5, .6), .35, .7), co, (.68, .60, .5), "MULTIPLY")
    co = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .6), co, (.35, .28, .2), "MULTIPLY")
    if paint:
        co = paint_over(n, co, paint, c)
    co = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.4, 6, .7, seed=3), .5, .8), dirt), co, mat.rgb("#4a3826"))
    return n.finish(co, rough, 0, n.bump(h, .8 * relief, np.ptp(t.z) * CM * size * 1.5), Coat_Weight=lacquer, Coat_Roughness=.12)


def m_inlay(name, c="#7f7d7a", gold="#d9a441", pat="arabesque", size=1.0, rough=.33, turn=0.0, cover=1.0, **kw):
    """steel with a pattern of gold laid in"""
    n = mat.Net(name)
    q = pat.split(",")
    t = pattern(q[0], ["#000000", "#ffffff", "#ffffff", "#ffffff"])
    sz = (t.w * size, t.h * size)
    m = tex(n, picture("hg_mask_" + q[0], t.c), sz, True, turn)
    m = n.math("MULTIPLY", m, n.ramp(n.noise(3.5, 6, .75), .24, .42, .1, 1), clamp=True)
    s_ = n.noise(3.2, 6, .7, dist=.4)
    st = n.mix(n.ramp(s_, .4, .75), mat.rgb(c), mat.shade(mat.rgb(c), .35))
    st = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .7), st, (.02, .018, .015))
    st = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .06, .5), .35), st, (.8, .8, .78))
    co = n.mix(m, st, mat.rgb(gold))
    return n.finish(co, n.math("ADD", rough - .1, n.math("MULTIPLY", s_, .25)), 1.0, n.bump(m, .5, .006))


def m_curl(name, c="#16130f", size=.55, rough=.62, deep=1.0, **kw):
    """tight curls of a lamb's fleece (karakul); size: width of one curl in cm"""
    n = mat.Net(name)
    c = mat.rgb(c)
    w = size * 26
    v = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.uv(1 / (w * CM)), i1=n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(1), Scale=4.0 / size, Detail=1.0), Scale=.05))
    h = tex(n, picture("hg_curl", curl_tile()), None, True, vec=v)
    f = n.noise(26 / size, 3, .7)
    co = n.mix(n.ramp(h, .15, .9), mat.shade(c, .22), mat.shade(c, 1.5))
    co = n.mix(n.math("MULTIPLY", n.ramp(f, .45, .8), .35), co, mat.shade(c, 2.4))
    co = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .4), .7), co, mat.shade(c, .2))
    return n.finish(co, rough, 0, n.bump(f, .35, .02 * size, n.bump(h, .8 * deep, .032 * size)), Sheen_Weight=.4, Sheen_Roughness=.35, Specular_IOR_Level=.4)


def m_carved(name, c="#6b4a2e", rough=.72, wear=.35, dirt=.35, gloss=.03, seed=0, paint=None, **kw):
    """wood that can be painted: vertex attributes pc (colour, linear) and pm (how much), or paint=visor (see paintable)"""
    m = mat.wood(name, mat.rgb(c), rough=rough, wear=wear, dirt=dirt, gloss=gloss, seed=seed, axis="z")
    n, b = net(m)
    old = b.inputs["Base Color"].links[0].from_socket
    chip = n.math("MULTIPLY", n.attr("pm", "Fac"), n.ramp(n.noise(5.5, 7, .75, seed=seed), .28, .40, .15, 1), clamp=True)
    chip = n.math("MULTIPLY", chip, n.math("SUBTRACT", 1, n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .10, .45), .6)), clamp=True)
    pc = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .6), n.attr("pc", "Color"), (.01, .01, .01))
    pc = n.mix(n.ramp(n.noise(2.2, 5, .7), .35, .75), pc, (.72, .68, .62), "MULTIPLY")
    n.t.links.new(paint_over(n, old, paint, c) if paint else n.mix(chip, old, pc), b.inputs["Base Color"])
    return m


def m_abalone(name, c="#3f8f8a", rough=.18, **kw):
    """mother of pearl of the abalone (paua) shell: bands of blue, green and pink"""
    n = mat.Net(name)
    a, b = n.noise(5.5, 3, .5, dist=1.6), n.noise(13, 3, .6, dist=.8, seed=4)
    co = n.mix(n.ramp(a, .30, .48), mat.rgb("#1f5f86"), mat.rgb(c))
    co = n.mix(n.ramp(a, .50, .60), co, mat.rgb("#9ad0b0"))
    co = n.mix(n.ramp(a, .62, .74), co, mat.rgb("#b88aa8"))
    co = n.mix(n.math("MULTIPLY", n.ramp(b, .5, .7), .6), co, mat.rgb("#dfe6da"))
    return n.finish(co, rough, .25, n.bump(b, .15, .02), Coat_Weight=1.0, Coat_Roughness=.05)


def net(m):
    """helper to go on editing a finished material -> (Net, shader node)"""
    n = mat.Net.__new__(mat.Net)
    n.m, n.t, n.memo = m, m.node_tree, {}
    n.out = next(x for x in n.t.nodes if x.type == "OUTPUT_MATERIAL")
    return n, next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED")


OWN = dict(cloth=m_cloth, muslin=functools.partial(m_cloth, kind="muslin"), satin=functools.partial(m_cloth, kind="satin"), fur=m_fur, mail=m_mail, basket=m_basket, inlay=m_inlay, curl=m_curl, carved=m_carved, abalone=m_abalone)


def know(text):
    """tells mat.py about one of the materials above, given by its description"""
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

    def build(nm):
        old = bpy.data.materials.get(nm)                         # empty stand-in left by a modifier call of core.py
        if old:
            old.name = "old"
        m = OWN[w[0]](nm, **({"c": c[0]} if c else {}), **kw)
        if old:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    mat.define(text, build)
    return text


# ================================================================ finish
RAW = ("feather", "picture")                                    # materials whose uv is a share, not a length


def finish(parts, cover=None, fit=(1, 1)):
    p = parts if isinstance(parts, Part) else join(parts)
    p = p.copy()
    p.mats = [{"gold": GILT, "silver": SILVER}.get(m, m) for m in p.mats]
    for m in p.mats:
        know(m)
    k = np.array([1.0 if m.split()[0] in RAW or m in SHARE else CM for m in p.mats])
    p.uv = p.uv * np.repeat(k[p.mi], np.diff(p.fs))[:, None]
    z, k = -p.v[:, 2], p.at.pop("trail", None)
    p.v = head.place(p.v)
    p = p.skin("Head")
    if k is not None and k.any():                                # parts marked by trail()
        r = [np.ones(len(z))] + [smooth(z, a, b) * k for a, b in ((2, 9), (9, 19), (46, 60), (62, 74))] + [np.zeros(len(z))]
        p.w = {n: r[i] - r[i + 1] for i, n in enumerate(("Head", "Neck", "Ribcage", "Spine1", "Pelvis"))}
    return p, cover


SHARE = set()


# ================================================================ details used by many types
def mt(c, kind="wool"):
    """'#rrggbb' gets the kind in front, anything longer is a whole material text"""
    return "%s %s" % (kind, c) if c.startswith("#") else c


def mix_(a, b, k=.5):
    """screen colour between two"""
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in col(a) * (1 - k) + col(b) * k)


def hexa(c, default="#4a3424"):
    """the first colour in a material text"""
    return next((w for w in c.replace(",", " ").split() if w[0] == "#"), default)


def cover_of(parts, add=.35, lo=-1.0):
    """cover dict from the lowest points of the parts that hug the head"""
    V = np.concatenate([p.v for p in (parts if isinstance(parts, list) else [parts])])
    a, r = np.degrees(np.arctan2(V[:, 1], V[:, 0] + .6)), np.hypot(V[:, 0] + .6, V[:, 1])
    V = np.c_[V, np.abs(a), r]
    g = lambda m, d: float(max(lo, np.percentile(V[m, 2], 1) + add)) if m.sum() > 3 else d
    return dict(front=g(V[:, 3] < 25, 6.0), side=g((V[:, 3] > 55) & (V[:, 3] < 115), 4.5), back=g(V[:, 3] > 150, 2.0))


def cuff(s, height=5.0, lean=1.4, gap=.25, t=.3, mat="velvet #17140f", splits=(), n=None, a0=None, a1=None, u=0.0, rows=8, curve=.6):
    """a brim turned up along the band edge of a Shell. height: number or function of the angle, lean: how far its rim stands off (number or function),
    splits: [(angle, half width in degrees)] = notches open to the top"""
    whole = a0 is None
    n = n or s.P.shape[1]
    a = np.linspace(*((0, 360) if whole else (a0, a1)), n, endpoint=not whole)
    H = np.broadcast_to(height(a) if callable(height) else height, a.shape).astype(float).copy()
    E = np.broadcast_to(lean(a) if callable(lean) else lean, a.shape)
    for c, w in splits:
        d = np.abs((a - c + 180) % 360 - 180)
        H = H * np.clip(d / w, .06, 1) ** .75
    P = np.stack([s.at(a, u + H * q, gap + t / 2 + (E * q ** (1 + curve))) for q in np.linspace(0, 1, rows)])
    if whole:
        P = np.concatenate([P, P[:, :1]], 1)
    p = slab(P, t, mat)
    p.grid = P
    return p


def edge_of(P, off=0.0):
    """edge function for drop() from a Shell: points at the angle a on its band edge"""
    return lambda a: P.at(a, off, .05)


def fan(L=11.0, w0=2.2, open=70, pleats=9, depth=.45, t=.08, mat="muslin #ece6d6", gold=None, seed=0):
    """a stiff pleated cloth fan standing on the origin, front to +x (turra)"""
    m = pleats * 4 + 1
    x = np.linspace(-1, 1, m)
    rng = RNG(seed)
    P = []
    for q in np.linspace(0, 1, 9):
        r = L * q
        a = np.radians(open / 2 * x) * (.25 + .75 * q)
        y = np.sin(a) * r + x * w0 / 2 * (1 - q)
        z = np.cos(a) * r * (1 + .03 * noise(np.stack([x * 4, 0 * x + seed], 1), .6, seed) * q)
        P.append(np.stack([depth * (.35 + .65 * q) * np.abs(((x * pleats) % 2) - 1) * 1.6 - .06 * r * q, y, z], 1))
    P = np.array(P)
    if gold:
        return slab(P[:-1], t, mat, True) + slab(np.stack([P[-2] * .35 + P[-1] * .65, P[-1]]) + (.05, 0, 0), t, gold, True)
    return slab(P, t, mat, True)


def gem(r=.5, c="#8a0f1a", metal="gold", flat=.6, seg=12):
    """a cut stone in a rim, looking to +x"""
    dome_ = lathe([(r, 0), (r * .96, r * flat * .45), (r * .6, r * flat * .9), (0, r * flat)], seg, "glass %s" % c).rot("y", 90)
    a = np.arange(seg * 2) * np.pi / seg
    return dome_ + tube(np.stack([0 * a + .03, np.cos(a) * r * 1.06, np.sin(a) * r * 1.06], 1), r * .17, 6, metal, closed=True)


def brooch(r=1.5, stone="#8a0f1a", metal="gold", petals=8, beads="pearl", ry=1.25):
    """jewel for the front of a turban or helmet, looking to +x"""
    P = [lathe([(r, 0), (r * 1.02, .10), (r * .9, .24), (r * .5, .34), (0, .36)], 28, metal).rot("y", 90), gem(r * .40, stone, metal).move(.33, 0, 0)]
    for i in range(petals):
        a = 2 * np.pi * i / petals
        P.append((ball(r * .13, beads, 8) if i % 2 == 0 or not petals % 2 == 0 else gem(r * .13, "#0f5a3a", metal, seg=8)).move(.28, math.cos(a) * r * .72, math.sin(a) * r * .72))
    a = np.arange(44) * 2 * np.pi / 44
    P.append(tube(np.stack([0 * a + .08, np.cos(a) * r, np.sin(a) * r], 1), .09, 6, metal, closed=True))
    return join(P).scale((1, 1, ry))


def aigrette(L=11.0, color="#1a1718", n=70, spread=.22, droop=.35, seed=0, w=.035):
    """stiff heron hairs with fine ends, growing along +z from the origin and nodding back (-x)"""
    rng = RNG(seed + 2)
    D = np.stack([rng.normal(-.05, .10, n), rng.normal(0, spread, n), np.ones(n)], 1)
    q = strands(rng.normal(0, .10, (n, 3)) * (1, 1, 0), D, L * rng.uniform(.6, 1.05, n), (1, 0, 0), w, 7, 0, .015, "fur " + color, seed, root=.8, turn=.4)
    z = np.clip(q.v[:, 2] / L, 0, 1.1)
    q.v[:, 0] -= droop * L * z ** 2 * .7
    return q + lathe([(0, -.3), (.32, -.2), (.42, .5), (.30, 1.1), (.36, 1.3), (0, 1.35)], 10, "gold")


def veil(up=(-.8, 2.6, 1.6), lo=(-12.5, -12.0, -10.5), pad=(.45, 1.3), folds=4, fold=.32, sag=1.6, t=.3, mat="cotton #1c2440", fit=(1, 1), n=96, rows=20, seed=0, flare=.0):
    """cloth wound round the lower face and the neck: upper and lower edge at front, side, back; pad: distance at the upper and lower edge; folds sag by so many cm in front"""
    sk = skull(fit)
    a = np.arange(n) * 2 * np.pi / n
    zu, zl = level(up, a), level(lo, a)
    P, N_ = [], np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    r0 = None
    for q in np.linspace(0, 1, rows):
        z = zu + (zl - zu) * q
        r = np.maximum(sk.out(a, np.clip(z, -12.5, 12), True, True), shoulder(a, z)) + pad[0] + (pad[1] - pad[0]) * q
        r0 = r if r0 is None else np.maximum(r, r0 - (.30 - flare) * (zu - zl) / rows)
        r0 = np.real(np.fft.ifft(np.fft.fft(r0) * np.exp(-(np.fft.fftfreq(n) * n / 11) ** 2)))
        ph = q * folds + sag / np.maximum(zu - zl, 1) * folds * np.cos(a) * .5 + .35 * noise(np.stack([np.cos(a) * 2, np.sin(a) * 2, 0 * a + q * 2], 1), 1.4, seed)
        f = np.abs(np.sin(ph * np.pi)) ** .8 - .5
        rr = r0 + fold * f * smooth(q, 0, .12) + (sag * .25 * np.clip(np.cos(a), 0, 1) ** 2) * q
        P.append(np.stack([sk.X + rr * np.cos(a), rr * np.sin(a), z], 1))
    P = np.array(P)
    X = np.concatenate([(P - N_ * t)[::1], P[::-1]])
    return sheet(np.concatenate([X, X[:1]]), mat)


def fringe(P, n=60, L=2.2, mat="fur #e8e0cc", r=.06, D=(0, 0, -1), seed=0, tuft=0):
    """threads hanging from the points of a line; tuft: bundled in so many knots"""
    rng = RNG(seed)
    P = np.asarray(P, float)
    t = rng.random(n)
    if tuft:
        t = (np.floor(t * tuft) + .5 + rng.normal(0, .10, n)) / tuft
    t = np.clip(t, 0, 1) * (len(P) - 1)
    i = np.minimum(t.astype(int), len(P) - 2)
    q = P[i] + (P[i + 1] - P[i]) * (t - i)[:, None]
    return strands(q, np.asarray(D, float) + rng.normal(0, .08, (n, 3)), L * rng.uniform(.8, 1.1, n), unit(q - (Skull.X, 0, 0)) * (1, 1, .01), r, 3, .4, .02, mat, seed, root=.8, tip=1.05)


def finial(kind="spike", h=6.0, r=.8, mat="brass"):
    """top piece of a helmet or hat, standing on the origin"""
    R = dict(spike=[(r * 1.9, -.1), (r * 1.8, .15), (r * .9, .5), (r * .7, 1.0), (r * 1.15, 1.5), (r * .75, 2.0), (r * .55, h * .5), (r * .34, h * .8), (0, h)],
             ball=[(r * 1.5, -.1), (r * 1.4, .15), (r * .6, .5), (r * .5, .8), (r * .9, 1.2), (r * 1.05, 1.8), (r * .8, 2.4), (0, 2.75)],
             tube=[(r * 1.8, -.1), (r * 1.7, .2), (r * .8, .6), (r * .6, 1.2), (r * .6, h - .6), (r * .85, h - .4), (r * .85, h), (r * .5, h), (r * .45, h - .8), (0, h - .8)],
             button=[(r * 1.6, -.05), (r * 1.6, .2), (r * .9, .45), (r * .95, .6), (r * 1.2, 1.0), (r * 1.15, 1.5), (r * .7, 1.95), (0, 2.1)],
             lotus=[(r * 2.4, -.1), (r * 2.6, .2), (r * 1.9, .6), (r * 1.0, .9), (r * .8, 1.3), (r * 1.5, 1.9), (r * 1.3, 2.5), (r * .5, 3.0), (r * .6, 3.4), (r * .3, h * .8), (0, h)])[kind]
    return lathe(R, 20, mat)


def on_top(s, part, off=-.1):
    """sets a piece modelled along +z on the crown of a hat"""
    m = np.eye(4)
    z = s.axis
    x = unit(np.cross((0, 1, 0), z))
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, s.P[-1, 0] + z * off
    return part.xf(m)


# ================================================================ the list of names
GILT = "gold #c4923a rough=.50 tarnish=.55"
SILVER = "silver #c2bfb6 rough=.40 tarnish=.45"
BEAD = "plain %s rough=.25 coat=1 var=.05 bumpy=0"
TYPES = {}


def hat(names, **defaults):
    """registers a builder f(fit, **options) -> (parts, cover) under one or more names"""
    def reg(f):
        for nm in names.split():
            TYPES[nm] = (f, defaults)
        return f
    return reg


def also(names, of, **defaults):
    """another version of a type: the same builder with other defaults"""
    f, d = TYPES[of]
    for nm in names.split():
        TYPES[nm] = (f, {**d, **defaults})


def make(name, color=None, trim=None, fit=(1, 1), limit=30000, detail=1.0, **kw):
    """-> (part in units, rest pose, bone Head; cover). color, trim: '#rrggbb' or a whole material text.
    limit: triangles; if there are more, the hairs are made fewer and broader (None: all of them); detail: share of the hairs"""
    global DETAIL, SOFT
    if name not in TYPES:
        raise ValueError("no headgear '%s'. Known: %s" % (name, " ".join(sorted(TYPES))))
    f, d = TYPES[name]
    kw = {**d, **kw}
    for k, v in (("color", color), ("trim", trim)):
        if v is not None:
            kw[k] = v
    try:
        for i in range(2):
            DETAIL, SOFT = detail, 0
            p, cover = finish(*f(fit=fit, **kw), fit)
            t = len(p.lv) - 2 * (len(p.fs) - 1)
            if not limit or t < limit * 1.1 or not SOFT:
                break
            detail = float(np.clip(detail * (limit - t + SOFT) / SOFT, .14, 1))
    finally:
        DETAIL = 1.0
    return p, cover


names = lambda: sorted(TYPES)


def label(text, size=.42, color="#cfc6b4"):
    """flat writing in the plane seen from +x, centred"""
    cu = bpy.data.curves.new("label", "FONT")
    cu.body, cu.size, cu.align_x, cu.resolution_u = text, size, "CENTER", 2
    ob = bpy.data.objects.new("label", cu)
    bpy.context.scene.collection.objects.link(ob)
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    me.calc_loop_triangles()
    v = np.array([q.co[:] for q in me.vertices]).reshape(-1, 3)
    p = Part(np.stack([0 * v[:, 0], v[:, 0], v[:, 1]], 1), np.array([t.vertices[:] for t in me.loop_triangles]).reshape(-1, 3), mat="plain %s rough=1 var=0 bumpy=0" % color, smooth=False)
    ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    bpy.data.objects.remove(ob)
    return p


def contact(items, page=0, per=28, cols=7, az=-32, el=7, dx=3.5, dz=4.4, turn=0, text=True):
    """contact sheet on real heads (look.py --views az:el). items: [(people for people.face, "name name name")]; a name may carry options: "kabuto|mask=True|crest_='sun'" """
    import time, ast
    from . import people as pe
    al, e = math.radians(az), math.radians(el)
    side, up = np.array([-math.sin(al), math.cos(al), 0]), np.array([-math.cos(al) * math.sin(e), -math.sin(al) * math.sin(e), math.cos(e)])
    todo = [(who, n, i) for who, t in items for i, n in enumerate(t.split())]
    out, faces, c = [], {}, np.array([.6, 0, 12.6])
    for k, (who, n, i) in enumerate(todo[page * per:(page + 1) * per]):
        if (who, i % 4) not in faces:
            P = pe.face(who, variant=i % 4, age=24 + 7 * (i % 4))
            m = head.skin_part(P.face, 1.0, P.skin, shave=.3, hair=(.010, .008, .006), scalp=head.scalp_mask(head.template(1.0)["v"]) * .9, brow=.9, lash=.9)
            faces[who, i % 4] = P, [q.bend(head.place) for q in (m, head.eyes(P.face))]
        P, B = faces[who, i % 4]
        t = time.time()
        q = n.split("|")
        p, cover = make(q[0], fit=(P.face["width"], P.face["depth"]), **{a: ast.literal_eval(b) for a, b in (x.split("=", 1) for x in q[1:])})
        print("%-30s %.2f s %6d triangles  cover %s" % (n, time.time() - t, len(p.lv) - 2 * (len(p.fs) - 1), cover and " ".join("%s %.1f" % x for x in cover.items())))
        o = side * (k % cols) * dx - up * (k // cols) * dz
        out += [x.copy().rot("z", turn, about=c).move(*(o - c)) for x in B + [p]]
        if text:
            l = label(n.split("|")[0], .30)
            out.append(Part(l.v @ np.stack([np.cross(side, up), side, up]) + o - up * 1.95 + np.cross(side, up) * 2, lv=l.lv, fs=l.fs, uv=l.uv, mats=l.mats, smooth=False))
    return out


# ================================================================ turbans
def coils(n, lo=8, hi=40, side=5, back=14, alt=3, lean=0, w=5.5, w1=None, rng=None, jit=1.5):
    """n turns rising from elevation lo to hi (front); side, back: how much lower they run there at the bottom; alt: they tilt left and right in turns; lean: all to the left"""
    L = []
    for i in range(n):
        q = i / max(n - 1, 1)
        e, k = lo + (hi - lo) * q, 1 - q * .6
        s = alt * (1 if i % 2 else -1) * (1 - .4 * q) + lean
        j = rng.normal(0, jit, 4) if rng is not None else np.zeros(4)
        L.append(dict(way=np.array([e, e - side * k + s, e - back * k, e - side * k - s]) + j * (.4 + q), w=w + ((w1 or w) - w) * q))
    return L


def over_top(n=5, w=8.5, lo=22, rng=None, a0=20, t=.28):
    """strips running over the crown"""
    return [dict(way=[(a, lo), (a + 4, 52), (a + 60, 87), (a + 176, 52), (a + 180, lo - 8)], w=w, t=t, fold=.22, closed=False) for a in [a0 + i * 180 / n + (rng.normal(0, 6) if rng is not None else 0) for i in RNG(n).permutation(n)]]


def style_laps(style, turns, w, rng):
    """the turns of a named way of winding"""
    if style == "round":                                         # plain round turban
        return over_top(5, w * 1.6, rng=rng) + coils(turns, 9, 40, 5, 14, 4, w=w, rng=rng)
    if style == "cross":                                         # turns cross over the forehead (Ottoman, Omani)
        return over_top(5, w * 1.6, rng=rng) + coils(turns, 11, 42, 7, 13, 10, w=w, rng=rng)
    if style == "sikh":                                          # layers rise in an inverted V over the forehead
        L = over_top(5, w * 1.7, rng=rng, a0=80)
        for i in range(turns):
            q = i / max(turns - 1, 1)
            for sg in (1, -1):
                e0, e1 = 50 - 34 * q, 13 - 9 * q
                L.append(dict(way=[(-sg * 18, e0 + 9), (sg * 12, e0), (sg * 55, (e0 + e1) / 2 + 5 - 6 * q), (sg * 100, e1 - 2), (sg * 145, e1 - 8 + 8 * (1 - q)), (sg * 192, e1 - 4 + 10 * (1 - q))], w=w, closed=False, ends=(3, 3)))
        return L
    if style == "flat":                                          # broad and flat (Maratha pagdi)
        return over_top(5, w * 1.6, rng=rng) + coils(turns, 9, 31, 4, 9, 6, w=w, rng=rng)
    if style == "loose":                                         # big careless turns (Pathan, Baluchi, Hausa)
        L = over_top(5, w * 1.6, rng=rng) + coils(turns, 9, 46, 6, 15, 9, w=w, w1=w * 1.1, rng=rng, jit=4)
        return L
    if style == "coil":                                          # even narrow layers, forehead free (Vietnamese khan)
        return coils(turns, 8, 34, 2, 14, 2.4, w=w, rng=rng, jit=.4)
    if style == "high":                                          # tall, crossing at two heights (Persian, Rajput court)
        return over_top(5, w * 1.6, rng=rng) + coils(turns, 10, 58, 6, 14, 7, w=w, rng=rng)
    raise ValueError(style)


def gathered(c, kind="cotton"):
    """thin cloth with fine gathers along the strip"""
    w = c.split()
    if c.startswith("#"):
        return "cloth %s kind=%s pleat=1" % (c, kind)
    return "cloth %s kind=%s pleat=1" % (w[1], w[0]) if w[0] in ("cotton", "muslin", "linen", "silk") and len(w) == 2 else c


BULK = dict(small=(.55, .5, .55, .8), plain=(.6, .6, .6, 1.2), full=(1.2, 1.2, 1.2, 2.2))


@hat("turban")
def turban(fit, color="cotton #e6dfcf", trim=None, style="round", turns=8, w=5.2, t=.55, folds=3, fold=.36, bulk="plain", egg=None, cap=None, twist=0, seed=0, room=0.0, lean=0.0,
           tails=(), tail_w=7.0, fringe_=0, turra=0.0, turra_at=(20, 58), turra_open=95, band=None, band_way=(26, 12, -4, 22), band_w=3.4, jewel=None, plume_=None, laps=None, border=None, hooks=None, lift=0.0, wander=1.0, colors=None, cap_h=0.0, cap_point=1.0):
    """wound cloth. style: round cross sikh flat loose coil high, or laps=[dict(way=(front, left, back, right elevation), w=)] ; turns, w (width), t (thickness), folds, fold (depth) of the strip;
    bulk: small plain full or (front, side, back, top) padding; egg=(x, y, z, up): wound over a big round form; cap: material of a cap that shows on top; twist=n: turns twisted like a rope of n strands;
    tails: [(angle, elevation, length, width)], turra: length of a stiff fan, band: second cloth across the front, jewel: colour of the stone, plume_: aigrette feather(colour) ostrich(colour)"""
    rng = RNG(seed + 40)
    m, tr = gathered(color), mt(trim, "cotton") if trim else None
    pad = tuple(np.array(BULK[bulk] if isinstance(bulk, str) else bulk, float) + room)
    c = C0 if not egg else C0 + (0, 0, 3.0)
    W = Wind(Wind.egg(egg[:3], egg[3] - 3.0, fit=fit, pad=pad[0], c=c) if egg else Wind.over(fit, pad), c, mat=m)
    L = laps if laps is not None else style_laps(style, turns, w, rng)
    top = max(max(q["way"]) if np.ndim(q["way"]) == 1 else 90 for q in L)
    if cap:
        cp = W.dome(-2, 90, mat=mt(cap, "felt"), folds=0, off=.15)
        if cap_h:                                                # pointed or raised middle
            d = np.hypot(cp.v[:, 0] - c[0], cp.v[:, 1])
            cp.v[:, 2] += cap_h * np.clip(1 - d / 8.0, 0, 1) ** cap_point
    else:
        W.dome(4, 90, folds=0)
    for i, q in enumerate(L):
        q = {**dict(w=w), **q}
        wy = np.asarray(q.pop("way"), float)
        wy = wy + (np.array([0, lean, 0, -lean]) if wy.ndim == 1 else 0)
        cm_ = mt(colors[i % len(colors)], "cotton") if colors else m
        if twist:
            q.pop("w"), q.pop("closed", None) if wy.ndim == 1 else None
            W.rope(wy, r=t * 1.9, strands=3, pitch=twist, seed=seed + i, folds=5, closed=wy.ndim == 1, mat=cm_)
        else:
            W.lap(wy, **{**dict(t=t * rng.uniform(.85, 1.15), folds=folds, fold=fold, seed=seed * 7 + i, lift=lift, wander=wander, mat=cm_), **q})
    if band:
        W.lap(band_way, band_w, .5, 3, .22, seed=seed + 77, mat=mt(band, "silk"))
    seal = list(W.done())
    P = list(seal)
    if border:                                                   # a woven gold edge that shows on the last turn
        W.lap(np.asarray(L[-1]["way"]) + (np.array([4, 4, 4, 4]) if np.ndim(L[-1]["way"]) == 1 else 0), 1.3, .30, 1, .05, mat=mt(border, "silk"), seed=5)
        P.append(W.parts[-1])
    for i, tl in enumerate(tails):
        a, e, LL, ww = (tuple(tl) + (tail_w,) * 4)[:4]
        p, d = W.spot(a, e, -.5)
        q = hang(p, LL, d * 1.4 + (0, 0, .15), 18, fit, .9 + .4 * i, .66)
        up = np.concatenate([q[:, :2] - (Skull.X, 0), 0 * q[:, :1] + .2], 1)
        s = np.linspace(0, 1, 18)
        r_ = ribbon(q, ww * smooth(s, -.45, .5), .13, 3, .34 * np.minimum(1, ww / 5), up, m, seed + i)
        P.append(r_)
        if fringe_:
            T, S, N = frames(q, up)
            x = np.linspace(-.5, .5, 9)[:, None] * ww
            P.append(fringe(q[-1] + S[-1] * x, int(ww * 16), fringe_, "fur " + hexa(tr or m, "#e6dfcf"), .07, tuft=max(3, int(ww * 1.1)), seed=seed))
    if turra:
        p, d = W.spot(*turra_at, -1.0)
        P.append(aim(fan(turra, 3.4, turra_open, 13, .55, mat=m, gold=mt(border, "silk") if border else None, seed=seed), p, d * .55 + (0, 0, 1), d * (1, 1, 0) + (.4, 0, 0)))
    if jewel:
        p, d = W.spot(0, L[-1]["way"][0] * .5 + 6 if np.ndim(L[-1]["way"]) == 1 else 18, .1)
        P.append(brooch(1.35, jewel).xf(aim_m(p, d)))
    if plume_:
        k, cc = plume_ if isinstance(plume_, tuple) else (plume_, "#1c1a1a")
        p, d = W.spot(6, 24, .25)
        f = dict(aigrette=lambda: aigrette(13, cc), feather=lambda: feather(17, 3.0, color=cc, seed=seed), ostrich=lambda: plume(17, 8, .9, 300, cc).rot("z", 180))[k]()
        P += [aim(f, p, d * .35 + (0, 0, 1), d), gem(.55, jewel or "#7a0f18").xf(aim_m(p, d))]
    if hooks:
        P += list(hooks(W))
    return P, cover_of(seal)


def aim_m(p, out, up=(0, 0, 1)):
    """4x4: +x of a piece looks outwards at p, its +z stays upright"""
    x = unit(out)
    y = unit(np.cross(up, x))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, np.cross(x, y), p
    return m


WHITE = "cotton #e8e2d4"
also("ottoman", "turban", color=WHITE, cap="felt #8f1d1a", style="cross", egg=(13.0, 12.6, 8.6, 6.4), w=6.2, t=.5, folds=4, fold=.30,
     laps=[dict(way=(e + 5 * g, e + 9 * g, e - 9 - 5 * g, e - 9 * g)) for i in range(15) for e, g in [(-3 + 52 * i / 14, (1 if i % 2 else -1) * (.35 + .65 * min(i / 4, 1)) * (1 - .3 * i / 14))]])
also("ottoman_small azap", "turban", color=WHITE, cap="felt #a3241c", style="cross", turns=7, w=4.6, bulk="full", t=.55)
also("bashi_bazouk", "turban", color="cloth pat=stripes,#c8a040:1,#7a1c1c:1.4,#e8dcc0:.4,#25406a:1.2 kind=silk pleat=1", trim="#c8a040", cap="felt #9c2018", style="loose", turns=6, w=5.4, t=.7, tails=((150, 0, 16, 6), (215, 2, 12, 5)), fringe_=3.0)
also("mughal", "turban", color="cloth pat=stripes,#a3271c:1.4,#d9aa48:.35,#a3271c:.8,#d9aa48:.2 kind=silk pleat=1", style="flat", turns=7, w=4.4, t=.5, band="cloth pat=flowers,#c89a3c,#8a1c1c,#f0e0b0 kind=silk gold=0 size=.45", band_w=2.6, jewel="#0f5a3a", plume_=("aigrette", "#1c1a1a"), bulk=(.7, .7, .9, 1.8))
also("mughal_plain", "turban", color="cotton #d9cfb8", style="flat", turns=7, w=4.4, t=.5, band="cotton #a8452a", bulk=(.7, .7, .9, 1.8))
also("rajput", "turban", color="cloth #b5371c kind=cotton pleat=1", style="high", twist=9, t=.64, laps=[dict(way=w_) for w_ in ((7, 3, -7, 3), (18, 15, 5, 12), (29, 27, 18, 23), (40, 40, 31, 34), (52, 53, 46, 48), (64, 68, 63, 63))], bulk=(.5, .5, .5, 1.6),
     tails=((160, -4, 26, 7),))
also("rajput_court", "turban", color="cloth pat=dots,#b3261a,#f2dfae,#e8b040 kind=cotton pleat=1", style="high", turns=8, w=4.6, t=.55, bulk=(.6, .6, .8, 2.4), lean=5, border="cloth pat=flowers,#d0a040,#8a1c1c,#f0e0b0 kind=silk gold=0", tails=((165, -4, 34, 7),), jewel="#8a0f1a", plume_=("aigrette", "#1c1a1a"))
also("maratha mavala", "turban", color="cloth #a8321e kind=cotton pleat=1", style="flat", turns=8, w=3.4, t=.62, folds=2, bulk=(.6, .8, .8, .9), lean=6, tails=((100, 6, 9, 4),))
also("pagdi", "turban", color="cloth #4a1520 kind=silk pleat=1.4", style="flat", turns=9, w=2.6, t=.7, folds=1, fold=.2, bulk=(1.4, 1.6, 1.4, .6), lean=7, wander=.3, border="gold", plume_=("aigrette", "#c9a24a"))
also("pathan", "turban", color="cotton #cdbf9f", style="loose", turns=7, w=6.0, t=.7, fold=.45, cap="cloth pat=arabesque,#7a1a1c,#d0a040 gold=1 size=.8", cap_h=6.5, bulk=(.8, .8, .9, 1.0), tails=((150, 2, 34, 8),), turra=12.0, turra_at=(20, 40),
     laps=coils(6, 9, 30, 6, 15, 9, w=6.0, rng=RNG(3), jit=3))
also("afghan", "turban", color="cotton #e3ddd0", style="loose", turns=9, w=6.4, t=.8, fold=.5, bulk=(1.4, 1.4, 1.4, 2.4), tails=((62, 4, 32, 8),))
also("afghan_dark", "turban", color="cloth pat=stripes,#20242c:1.6,#3a3f48:.25,#20242c:.5,#8a8a80:.12 kind=cotton pleat=1", style="loose", turns=8, w=6.4, t=.75, fold=.5, cap="felt #8a6a48", bulk=(1.0, 1.0, 1.0, 2.2), tails=((70, 4, 34, 8),))
also("sikh", "turban", color="muslin #7a1f2c", style="sikh", turns=6, w=5.2, t=.42, folds=5, fold=.20, bulk=(.8, 1.2, .8, 3.0), wander=.25)
also("sikh_army", "turban", color="cotton #a08a5c", style="sikh", turns=6, w=5.2, t=.42, folds=5, fold=.20, bulk=(.8, 1.2, .8, 3.0), wander=.25, band="cotton #8a1c1c", band_way=[(-60, 30), (-20, 38), (0, 42), (20, 38), (60, 30)], band_w=2.0)
also("omani", "turban", color="cloth pat=boteh,#e6dcc4,#7a2a4a,#2a5a5a,#c8a040 kind=wool size=.5", style="cross", turns=6, w=5.6, t=.5, folds=2, fold=.25, bulk=(.7, .7, .8, 1.4), tails=((60, 0, 11, 6),), fringe_=3.0, trim="#e6dcc4")
also("baluchi", "turban", color="cloth #3a3430 kind=cotton pleat=1", style="loose", turns=8, w=6.6, t=.8, fold=.55, bulk=(1.2, 1.4, 1.4, 2.0), tails=((120, 0, 36, 9),))
also("swahili zanzibar", "turban", color="cloth pat=stripes,#e6dcc4:2,#8a2a2a:.2,#e6dcc4:.3,#c8923a:.2 kind=cotton pleat=1", style="cross", turns=6, w=5.4, t=.55, cap="cloth pat=kofia kind=cotton", bulk=(.7, .8, .8, 1.2), tails=((75, -2, 14, 6),), fringe_=2.5, trim="#c8923a")
also("persian", "turban", color="muslin #ece7dc", style="cross", turns=10, w=5.4, t=.7, folds=4, bulk=(1.4, 1.6, 1.4, 2.6))
also("tofangchi", "turban", color="cloth pat=stripes,#8a5a2a:1.2,#d6b060:.5,#5a2a1c:.8,#e4d2a0:.25 kind=silk pleat=1", style="loose", turns=7, w=5.6, t=.75, bulk=(1.1, 1.1, 1.1, 1.0), tails=((140, 0, 12, 6),), hooks=lambda W: [qizil_cap(W, "felt #7fa6b8", 7.0, 2.6), aim(feather(19, 3.4, color="#d8d0c0", tip="#2a2420"), W.spot(40, 40, 0)[0], (.1, .35, 1), (1, .6, 0))])
also("bengali", "turban", color="muslin #e9e3d5", style="flat", turns=8, w=4.4, t=.6, folds=4, bulk=(1.2, 1.5, 1.2, 1.0), tails=((130, 2, 18, 7),))
also("fakir", "turban", color="cloth #c9793a kind=cotton pleat=1.5", style="round", turns=4, w=5.4, t=.42, bulk="small", tails=((170, -8, 18, 6), (200, -6, 13, 5)))
also("sepoy", "turban", color="wool #1c2238", style="round", turns=6, w=4.2, t=.5, folds=2, bulk=(1.0, 1.4, 1.2, 1.4), band="cotton #e8e2d4", band_way=(30, 26, 8, 6), band_w=1.4, tails=((178, -6, 12, 6),))
also("java_white", "turban", color="cotton #ebe6da", style="loose", turns=8, w=5.6, t=.75, bulk=(1.0, 1.3, 1.2, 1.6), tails=((95, 0, 22, 7),))
also("qing_wrap", "turban", color="cloth #20242e kind=cotton pleat=1", style="coil", turns=8, w=4.0, t=.95, folds=2, fold=.4, bulk=(.7, .8, .8, .9), laps=over_top(5, 9.0) + coils(8, 9, 32, 3, 10, 5, w=4.4))
also("tonkinese", "turban", color="cloth #17171c kind=cotton pleat=1", style="coil", turns=6, w=4.2, t=.6, folds=2, bulk="small", laps=over_top(5, 9.0) + coils(6, 8, 28, 3, 13, 5, w=4.4))


def qizil_cap(W, mat="felt #a8241c", h=11.0, r=2.4, ribs=12, bend=.12):
    """a ribbed baton or pointed cap standing out of a turban"""
    z = np.linspace(0, 1, 16)
    prof = np.interp(z, (0, .15, .55, .9, .97, 1), (1.5, 1.05, .82, .70, .5, 0)) * r
    a = np.arange(ribs * 4) * 2 * np.pi / (ribs * 4)
    k = 1 + .06 * np.abs(np.cos(a * ribs / 2)) - .03
    P = np.stack([np.stack([p * k * np.cos(a) - bend * h * q * q, p * k * np.sin(a), 0 * a + q * (h + 3)], 1) for q, p in zip(z, prof)])
    t, d = W.spot(0, 90, -2.0)
    return sheet(P, mt(mat, "felt")).move(t)


also("qizilbash", "turban", color="muslin #ece7dc", style="cross", turns=9, w=5.2, t=.65, folds=4, bulk=(1.2, 1.4, 1.2, 1.4),
     hooks=lambda W: [qizil_cap(W), aim(plume(17, 6, .7, 300, "#1a1718").rot("z", 160), W.spot(50, 42, -.3)[0], (-.1, .35, 1), (1, .5, 0)), aim(feather(20, 3.0, color="#1c1a1a"), W.spot(70, 40, -.3)[0], (-.15, .5, 1), (1, .6, 0))])


@hat("hausa sokoto")
def hausa(fit, color="cotton #e8e2d4", trim=None, turns=9, w=6.4, t=.8, down=False, ears=0, seed=0, tail=20, shine=False, high=0.0, **kw):
    """big Sudanic turban whose cloth runs under the chin and over the mouth (litham). down: mouth free, ears: the two knots of the royal guard"""
    m, v = gathered(color), gathered(trim or color)
    P, c = turban(fit, m, style="loose", turns=turns, w=w, t=t, fold=.5, bulk=(1.2, 1.5, 1.4, 2.0 + high), seed=seed, tails=((205, -4, tail, 9),) if tail else (), **kw)
    P.append(veil((-7.6 if down else -.9, 3.4, 1.0), (-12.6, -11.5, -10.0), (.5, 1.6), 5, .42, 2.4, .35, v, fit, seed=seed))
    if ears:
        for sg in (1, -1):
            q = path([(-1.0, sg * 4.5, 14.0), (-1.4, sg * 6.6, 19.0), (-1.2, sg * 7.4, 24), (-2.0, sg * 5.6, 23.0), (-2.6, sg * 4.4, 14.5)], 22)
            P.append(ribbon(q, 5.0, .14, 2, .35, mat=m, seed=sg + 3, up=np.repeat([[1.0, 0, .1]], 22, 0)))
    return P, dict(c, side=min(c["side"], 3), back=0)


also("dogarai", "hausa", color="cloth #a3201c kind=cotton pleat=1", trim="cloth #1f5a34 kind=cotton pleat=1", ears=1, turns=8)
also("tuareg", "hausa", color="cloth #1b2547 kind=satin pleat=2", turns=8, w=6.0, t=.7, tail=0)


@hat("keffiyeh")
def keffiyeh(fit, color="cloth pat=keffiyeh,#ece6da,#8a1a1a", trim="#15120f", wrapped=False, agal=True, seed=0, length=15):
    """head cloth with cord rings; wrapped: wound round the head and under the chin"""
    m = mt(color, "cotton")
    if wrapped:
        P, c = turban(fit, m, style="loose", turns=5, w=6.4, t=.45, folds=3, fold=.4, bulk="small", seed=seed, tails=((110, -4, 16, 8),))
        return P + [veil((-9.0, 1.5, .5), (-13, -12, -11), (.6, 1.8), 4, .45, 2.5, .3, m, fit, seed=seed)], c
    W = Wind(Wind.over(fit, (.55, .55, .55, .6)), mat=m)
    W.dome(0, 90, n=96, rows=16, folds=14, fold=.10)
    s = Shell(W.parts[0].v.reshape(16, 96, 3))
    e = lambda a: s.at(a, .6, -.02)
    P = [s.part(m, u0=.4)]
    L = lambda a: length + 5 * np.cos((np.abs(a - 180) - 0) * RAD) ** 2 + 2.5 * np.sin(a * RAD * 3)
    P.append(drape(e, L, 47, 313, .13, m, fit=fit, folds=13, fold=.75, flare=.14, gap=.5, rows=18, hug=.5, seed=seed))
    a = np.arange(80) * 4.5
    P.append(slab(np.stack([s.at(np.linspace(-49, 49, 30), u, o) for u, o in ((.35, .25), (.9, .16), (1.6, .10))]), .13, m))
    if agal:
        for i, u in enumerate((3.9, 4.75)):
            P.append(rope(np.concatenate([s.at(a, u, .35), s.at(a[:1], u, .35)]), .42, 3, 26, 7, mt(trim, "wool")))
    return P, dict(front=5, side=1, back=-4)


@hat("kurdish hamidiye")
def kurdish(fit, color="cloth pat=stripes,#20242c:1,#8a1f1f:.5,#20242c:.6,#d8c89a:.3 kind=silk pleat=1", trim="#d8c89a", cap="felt #d8cfb8", seed=0, high=0.0):
    """striped fringed silk wound round a felt cap"""
    P, c = turban(fit, color, trim, "loose", 7, 5.6, .75, fold=.5, bulk=(1.2, 1.4, 1.4, 1.6 + high), cap=cap, seed=seed, tails=((80, 0, 9, 5), (150, 0, 12, 6)), fringe_=4.0)
    rng = RNG(seed)
    a = np.linspace(-150, 60, 60)
    sk = skull(fit)
    q = sk.ring(a * RAD, level((5.4, 4.2, 1.5), a * RAD), 3.0, ears=True)
    P.append(fringe(q, 130, 3.6, "fur " + hexa(mt(trim)), .06, tuft=24, seed=seed))
    return P, c


@hat("shash ethiopian_wrap")
def shash(fit, color="muslin #ebe5d8", trim=None, seed=0, high=1.2, tails=True):
    """white cotton wound close to the head, tied behind"""
    P, c = turban(fit, color, trim, "round", 6, 5.0, .5, folds=4, fold=.32, bulk=(.5, .6, .7, high), seed=seed)
    if tails:
        P.append(knot((-10.8 * fit[1], 0, 3.0), (-1, 0, .1), 1.5, ((.6, 17, 5), (-.5, 13, 4.5)), gathered(color), fit, seed))
    return P, c


# ================================================================ caps of felt, cloth and fur: Middle East, Central and South Asia
def cap(rows, mat, fit=(1, 1), band=(5.8, 4.4, 1.8), crumple=.10, size=4.0, seed=0, room=.6, lining=True, **kw):
    """crown() with a lining and small dents -> Shell. rows only for the outside: (k, d, h, round, dx), the last one with k=0"""
    s = crown(([(1, -.32, min(3.2, rows[1][2])), (1, -.32, .15), (1, -.16, 0)] if lining else []) + [(1, 0, .12)] + list(rows), band, fit, room, **kw)
    s = s.crumple(crumple, size, seed) if crumple else s
    s.mat = mat
    return s


def over_edge(s, a=150, L=9.0, r=.45, color="#17182a", n=110, u_in=None, fit=(1, 1), seed=0, knob=True, flat=.8, w=.035):
    """a bundle of silk threads from the middle of the crown over its edge (fez tassel)"""
    m = "fur " + color
    top = s.top
    iu = np.linspace(top, u_in or top * .62, 9)
    P = s.at(np.full(9, a), iu, .22 + .1 * np.linspace(0, 1, 9))
    P[0] = s.P[-1, 0] + s.axis * .35
    q = hang(P[-1], L, unit(P[-1] - P[-2]) * 1.5, 10, fit, .3, .5)
    X = path(np.concatenate([P[::2], q[1:]]), 26)
    t = np.linspace(0, 1, 26)
    out = [lock(X, r * np.interp(t, (0, .08, .4, .55, 1), (.45, .5, .8, 1.0, 1.5)), n, m, w, seed, flat, .06, up=unit(X - s.P[-1, 0] + s.axis * 4 * np.clip(1 - t * 2.2, 0, 1)[:, None]), root=.8, tip=1.0)]
    if knob:
        out.append(ball(.42, "silk " + color, 10, (1, 1, .8)).move(s.P[-1, 0] + s.axis * .25))
        T = X[11:14]
        out.append(tube(path([T[0] + 0, T[1], T[2]], 5), r * 1.0, 10, "silk " + color))
    return out


@hat("fez")
def fez(fit, color="felt #9a1f1f", trim="#17182a", height=12.0, taper=.82, tassel=9.0, side=150, lean=2.0, soft=.10, wrap=None, badge=None, fold=0.0, seed=0, room=.6, band=(5.8, 4.4, 1.8), strap_=False):
    """felt cap with silk tassel (trim). height, taper (top: bottom), tassel: length, side: where it hangs, wrap: cloth wound round it, badge: brass plate, soft: dents"""
    h, k = height, taper
    top = [(k * .99, 0, h * .97, .9, 0), (k * .97, 0, h, 1), (k * .97, 0, h, 1), (k * .5, 0, h + .08, 1), (0, 0, h - .1, 1)]
    s = cap([(1 - (1 - k) * .28, 0, h * .35, .35), (1 - (1 - k) * .66, 0, h * .70, .7)] + top, mt(color, "felt"), fit, band, soft, 4.5, seed, room, tilt=lean)
    P = [s.part(mt(color, "felt"))]
    P.append(tube([s.P[-1, 0], s.P[-1, 0] + s.axis * .5], .16, 7, mt(color, "felt")))
    if tassel:
        P += over_edge(s, side, tassel, color=hexa(mt(trim)), fit=fit, seed=seed)
    if badge:
        P.append(plate_badge(badge).xf(s.frame(0, h * .42, .15)))
    if wrap:
        W = Wind(lambda D, c=C0: Wind.over(fit, (.8, .9, .8, 2.0))(D), mat=gathered(wrap))
        for q in coils(5, 8, 23, 4, 13, 4, w=4.0, rng=RNG(seed + 1)):
            W.lap(q["way"], q["w"], .5, 3, .28, seed=seed + int(q["way"][0] * 3))
        P += W.done()
    if strap_:
        P.append(chin((82, 4.8), .9, .14, "leather #2a1a10", fit))
    return P, dict(front=6.0, side=4.6, back=2.2) if not wrap else cover_of(P[-3:])


def plate_badge(kind="crescent", r=1.9, metal="brass"):
    """small metal badge looking to +x: crescent (with star), sun, star, disc, bar"""
    a = lambda n: np.arange(n) * 2 * np.pi / n
    up = lambda o, t=.14: plate(np.asarray(o), t, bevel=.04, mat=metal, plane="yz")
    if kind == "crescent":
        t = np.linspace(-150, 150, 26) * RAD
        o = np.concatenate([np.stack([np.sin(t), np.cos(t)], 1) * r, (np.stack([np.sin(t), np.cos(t)], 1) * r * .80 + (0, -r * .30))[::-1]])
        o = o @ np.array([[1, 0], [0, -1.0]])
        q = a(10) + np.pi / 2
        st = np.stack([np.cos(q), np.sin(q)], 1) * np.where(np.arange(10) % 2, .17, .42)[:, None] * r
        return up(o[::-1]) + up(st + (0, r * .32))
    if kind == "star":
        q = a(10) + np.pi / 2
        return up(np.stack([np.cos(q), np.sin(q)], 1) * np.where(np.arange(10) % 2, .42, 1)[:, None] * r)
    if kind == "sun":
        q = a(48)
        return up(np.stack([np.cos(q), np.sin(q)], 1) * (np.where(np.arange(48) % 3 == 0, 1.0, .74))[:, None] * r) + lathe([(r * .52, .05), (r * .5, .2), (r * .3, .32), (0, .36)], 20, metal).rot("y", 90)
    if kind == "bar":
        return box(.12, r * 1.6, r * .8, metal, .05).move(.06, 0, 0)
    return lathe([(r, 0), (r, .1), (r * .86, .2), (r * .8, .12), (r * .3, .2), (0, .22)], 26, metal).rot("y", 90)


also("tarbush", "fez", color="felt #7d1a1c", height=14.0, taper=.84, tassel=11, side=120)
also("fez_soft", "fez", color="felt #a3211e", height=13.0, taper=.94, soft=.45, tassel=15, side=130, trim="#1c2a5a", lean=8)
also("fez_askari", "fez", color="felt #8f1d1c", height=11.5, taper=.88, tassel=9, side=95, trim="#141416", badge="bar", strap_=False)
also("fez_khaki", "fez", color="cotton #a08a5c", height=11, taper=.88, tassel=0, badge="disc")
also("fez_wrapped", "fez", wrap="#e8e2d4", height=13.5, tassel=10, side=140)
also("nizam", "fez", color="felt #9c1f1c", height=17.0, taper=.96, tassel=17, side=165, soft=.25, lean=6, trim="#1c2a5c")
also("fez_tall_dark", "fez", color="felt #34161a", height=15.0, taper=.86, tassel=11, side=60, trim="#101014")


@hat("sikke")
def sikke(fit, color="felt #b08a5e", trim=None, height=25.0, k=.86, seed=0, wrap=None, band=(5.8, 4.4, 1.8), lean=2.0, round_=1.0, crumple=.16):
    """tall felt cap of the dervishes; also the general tall felt cap (height, k: width of the top)"""
    h, m = height, mt(color, "felt")
    s = cap([(1.02, .25, 1.2), (1.01, .1, h * .3, .3), ((1 + k) / 2, .0, h * .62, .8), (k, 0, h * .80, 1), (k * .80, 0, h * .93, 1), (k * .45, 0, h * .99 + .1 * round_, 1), (0, 0, h + .2, 1)], m, fit, band, crumple, 5.0, seed, tilt=lean)
    P = [s.part(m)]
    if wrap:
        W = Wind(Wind.over(fit, (1.0, 1.0, 1.0, 2.0)), mat=gathered(wrap))
        for q in coils(6, 8, 26, 3, 13, 5, w=4.4, rng=RNG(seed)):
            W.lap(q["way"], q["w"], .55, 3, .3, seed=int(q["way"][0] * 5) + seed)
        P += W.done()
    return P, dict(front=6.0, side=4.6, back=2.2)


also("sikke_destar", "sikke", wrap="#3a5a40")
also("felt_tall topcu", "sikke", color="felt #1c1a1c", height=22, k=.95, lean=14, crumple=.35)
also("kolah", "sikke", color="felt #6a5038", height=12.5, k=.88, lean=3)
also("kullah", "sikke", color="cloth pat=arabesque,#7a1a1c,#d0a040 gold=1 size=.8", height=16.5, k=.40, lean=2, crumple=.06)


@hat("kavuk")
def kavuk(fit, color="felt #8f1d1a", trim="cotton #e8e2d4", height=19.0, ribs=22, wrap=True, seed=0, flare=1.16):
    """quilted cap of Ottoman officials, usually with a cloth wound round it"""
    m = mt(color, "felt")
    h = height
    s = cap([(1.02, .1, h * .25), (1.06, .2, h * .5, .6), (flare, 0, h * .80, 1), (flare * .96, 0, h * .95, 1), (flare * .6, 0, h * 1.02, 1), (0, 0, h * 1.0, 1)], m, fit, crumple=0, n=ribs * 6, per=5)
    s = s.push(lambda P, A, U: .38 * (np.abs(np.cos(A * RAD * ribs / 2)) ** .6 - .5) * smooth(U, 1, 5) * (1 - smooth(U, s.top - 6, s.top - .5) * .8))
    P = [s.part(m)]
    if wrap:
        W = Wind(Wind.egg((11.6, 11.2, 7.5), 3.5, fit=fit, c=C0), mat=gathered(trim))
        for q in coils(7, 8, 34, 4, 13, 9, w=5.2, rng=RNG(seed)):
            W.lap(q["way"], q["w"], .5, 4, .3, seed=int(q["way"][0] * 5) + seed)
        P += W.done()
    return P, dict(front=5.0, side=3.6, back=2.0)


@hat("bork janissary")
def bork(fit, color="felt #e3dcc8", trim="cloth pat=arabesque,#7a5a20,#d9ac4a,#f0e0b0 kind=silk gold=1 size=.8", length=1.0, holder="spoon", plume_=None, seed=0, band_h=5.6, h=17.0):
    """white felt cap whose upper half falls down behind; gold band (trim) and a brass socket in front (holder: spoon, plume or None)"""
    m = mt(color, "felt")
    s = crown([(1, -.35, 3.2), (1, -.35, .15), (1, -.18, 0), (1, 0, .12), (1.0, .15, 2), (1.0, .1, band_h + 1.0, .1)], (5.8, 4.4, 1.8), fit, .7, tilt=2)
    o, X, Y, Z = s.o, s.T[:, 0], s.T[:, 1], s.T[:, 2]
    q = np.array([(0, band_h + .8), (-.1, h * .55), (-1.4, h * .84), (-5.8, h * 1.03), (-11.0, h * .93), (-13.8, h * .56), (-14.8, h * .08), (-15.1, -h * .5 * length), (-14.9, -h * length)], float)
    C = path(np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]], 36)
    t = np.linspace(0, 1, 36)
    ln = s.P[-1] - o                                            # outline where the tube begins
    L = ln @ s.T
    hx0, hy0 = np.ptp(L[:, 0]) / 2, np.ptp(L[:, 1]) / 2
    cx = L[:, 0].mean()
    hx = np.interp(t, (0, .12, .30, .42, .55, .75, 1), (hx0, hx0 * .97, hx0 * .62, 3.0, 1.5, .85, .65))
    hy = np.interp(t, (0, .2, .42, .6, 1), (hy0, hy0 * 1.0, 8.6, 9.0, 9.4))
    a = np.arange(72) * np.pi / 36
    T = unit(np.gradient(C, axis=0))
    Nn = np.stack([T[:, 2], 0 * t, -T[:, 0]], 1)                 # towards the front / top side
    pw = np.interp(t, (0, .4, 1), (1.0, .8, .62))[:, None]
    ca, sa = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** pw, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** pw
    P = C[:, None] + (cx * (1 - smooth(t, 0, .2)))[:, None, None] * np.array([1.0, 0, 0]) + Nn[:, None] * (ca * hx[:, None])[..., None] + np.array([0, 1.0, 0]) * (sa * hy[:, None])[..., None]
    f = smooth(t, .25, .55)[:, None] * (.22 * np.sin(np.sin(a) * 9 + 1.0) + .5 * noise(np.stack([np.broadcast_to(np.sin(a) * 3, P.shape[:2]), np.broadcast_to(t[:, None] * 5, P.shape[:2])], -1), 1.0, seed))
    P = P + Nn[:, None] * (f * np.where(np.cos(a) > 0, 1, .8))[..., None]
    tube_ = P @ s.T.T + o
    tube_[0] = s.P[-1]
    tube_ += unit(tube_ - tube_.mean(1, keepdims=True)) * (.18 * noise(tube_, 5.0, seed + 3))[..., None] * smooth(t, .03, .2)[:, None, None]
    end = tube_[-1:] * .97 + tube_[-1].mean(0) * .03
    W = np.concatenate([tube_, end + (0, 0, .35), np.repeat(tube_[-1:].mean(1, keepdims=True) + (0, 0, .3), 72, 1)])
    out = [s.part(m), sheet(W, m), s.belt(.0, band_h, .22, mt(trim, "silk"), seg=7), s.ringcord(band_h + .1, .17, "gold", twist=True), s.ringcord(.1, .14, "gold")]
    if holder:
        g = "brass"
        sock = sweep([(0, 0, 0), (0, 0, 3), (0, 0, 9.5)], ring(16, 1.0, ry=.55), g, scale=np.array([[.85, .85], [1.0, 1.0], [1.25, 1.25]]), up=(1, 0, 0))
        sock += join([tube(np.stack([np.sin(b) * .55 * k + .0, np.cos(b) * k, 0 * b + z], 1), .11, 6, g, closed=True) for b in [np.arange(18) * np.pi / 9] for z, k in ((.1, .9), (3.0, 1.05), (6.2, 1.17), (9.4, 1.28))])
        sock += gem(.42, "#0f5a4a", "gold").move(.62, 0, 4.6)
        if holder == "spoon":
            sock += (body([(0, .30, -.2, .2), (5, .30, -.18, .18), (6.2, .42, -.16, .20), (7.2, 1.15, -.35, .15), (8.8, 1.45, -.55, .10), (10.4, 1.10, -.40, .10), (11.2, .3, -.1, .05)], 14, "walnut", axis="x").rot("y", -90).move(0, 0, 6.5))
        elif holder == "plume":
            sock += plume(24, 10, .7, 420, plume_ or "#ece7dc").rot("z", 180).move(0, 0, 8.5)
        out.append(sock.xf(s.frame(0, .4, .75)))
    return out, dict(front=6.0, side=4.6, back=2.2)


@hat("barata")
def barata(fit, color="felt #8f1a1a", h=15.0, tail=1.0, wide=1.0, seed=0, lean=3):
    """tall red felt cap with a flat top whose back falls down behind as a rounded bag (Ottoman gardeners' guard and New Order troops about 1800).
    Built between two outlines seen from the side: F = front, top and back of the bag, B = back of the crown and underside of the bag"""
    m = mt(color, "felt")
    s = crown([(1, -.35, 2.6), (1, -.35, .15), (1, -.18, 0), (1, 0, .12), (1.0, .10, 2), (1.0, .05, 5.2, .1)], (5.4, 4.2, 1.8), fit, .7, tilt=lean)
    o = s.o
    L = (s.P[-1] - o) @ s.T
    hx0, hy0 = np.ptp(L[:, 0]) / 2, np.ptp(L[:, 1]) / 2
    cx, z0 = L[:, 0].mean(), L[:, 2].mean()
    f0, b0 = cx + hx0, cx - hx0
    k = h / 15.0
    #        u     front/top outline              back/under outline                half width  squareness
    Q = [(.00, f0, z0,                    b0, z0,                      hy0, 1.0), (.07, f0 + .2, 8.0 * k,   b0 - .05, 6.6 * k,  hy0, 1.0), (.14, f0 + .3, 11.0 * k,  b0 - .1, 7.8 * k,   hy0 + .1, .97), (.20, f0 + .1, 13.4 * k,  b0 - .15, 8.8 * k,  hy0 + .1, .92),
         (.26, f0 - .8, 14.7 * k,         b0 - .2, 9.5 * k,            hy0, .85), (.34, f0 - 3.6, 15.4 * k, b0 - .3, 10.1 * k,   hy0 - .1, .74), (.43, cx + 1.5, 15.6 * k, b0 - .5, 10.5 * k,   hy0 - .3, .66), (.52, b0 + 4.2, 15.3 * k, b0 - .9, 10.6 * k,   hy0 - .9, .66),
         (.60, b0 - .6, 13.9 * k,         b0 - 1.5, 9.9 * k,           hy0 * .80, .72), (.68, b0 - 4.6, 10.6 * k,  b0 - 2.2, 7.9 * k, hy0 * .70, .80), (.76, b0 - 7.4, 6.2 * k,  b0 - 2.9, 4.4 * k, hy0 * .67, .86), (.85, b0 - 9.0, .8 - 1.2 * tail, b0 - 3.3, -.2 - 1.4 * tail, hy0 * .70, .9),
         (.93, b0 - 9.3, -5.2 * tail,     b0 - 3.4, -5.6 * tail,       hy0 * .74, .92), (1.0, b0 - 8.7, -9.0 * tail, b0 - 3.9, -9.0 * tail, hy0 * .70, .95)]
    Q = np.array(Q, float)
    n = 72
    t = np.linspace(0, 1, n)
    V = np.stack([np.interp(t, Q[:, 0], Q[:, i]) for i in range(1, 7)], 1)
    for _ in range(5):                                           # the corners become round
        V[1:-1] = .5 * V[1:-1] + .25 * (V[2:] + V[:-2])
    F, B, hy, pw = V[:, :2], V[:, 2:4], V[:, 4] * wide, V[:, 5]
    a = np.arange(72) * np.pi / 36
    ca, sa = np.cos(a)[None], np.sin(a)[None]
    ex = pw[:, None]
    ca, sa = np.sign(ca) * np.abs(ca) ** ex, np.sign(sa) * np.abs(sa) ** ex
    C, D = (F + B) / 2, (F - B) / 2
    P = np.stack([C[:, None, 0] + D[:, None, 0] * ca, hy[:, None] * sa, C[:, None, 1] + D[:, None, 1] * ca], -1)
    du = np.gradient(P, axis=0)
    dv = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    N = unit(np.cross(dv, du))
    N *= np.sign((N * (P - P.mean(1, keepdims=True))).sum(-1).mean())
    q = np.stack([P[..., 0], P[..., 1] * .8, P[..., 2]], -1)
    w = smooth(t, .55, .72)[:, None]
    lump = .20 * noise(q, 5.5, seed) + (.10 + .30 * w) * noise(q * (1.0, 1.0, .55), 2.8, seed + 2)
    dent = -.55 * np.exp(-((t - .60) / .035) ** 2)[:, None] * np.exp(-((np.abs(sa) - .55) / .35) ** 2) * np.clip(1.2 - np.abs(ca), 0, 1)       # the bag kinks where it turns down
    fold = -.42 * smooth(t, .58, .70)[:, None] * smooth(t, 1.0, .90)[:, None] * np.exp(-((hy[:, None] * sa - 1.3) / 1.1) ** 2) * (ca > 0)
    P = P + N * ((lump + dent + fold) * smooth(t, .02, .10)[:, None])[..., None]
    X = P @ s.T.T + o
    X[0] = s.P[-1]
    c1, r1 = X[-1].mean(0), X[-1] - X[-1].mean(0)
    d_ = unit(X[-1].mean(0) - X[-4].mean(0))
    end = np.stack([c1 + r1 * math.cos(b) + d_ * 2.4 * math.sin(b) for b in np.linspace(0, math.pi / 2, 9)[1:]])
    return [s.part(m), sheet(np.concatenate([X, end]), m), s.ringcord(.55, .10, m)], dict(front=5.6, side=4.4, back=2.2)


@hat("solak")
def solak(fit, color="cloth pat=arabesque,#b98a2c,#ecd08a,#7a1c1c kind=silk gold=0", trim="#efeae0", seed=0, height=17.0, fan_=True):
    """tall gilt cap of the sultan's guard with a white crest"""
    h, m = height, mt(color, "silk")
    s = cap([(1.0, .1, h * .4, .3), (1.02, .2, h * .85, .7), (1.03, .2, h, .8), (1.03, .2, h, .8), (.5, 0, h + .5, .8), (0, 0, h + .7, .8)], m, fit, crumple=.06, tilt=4)
    P = [s.part(m), s.belt(0, 3.0, .2, "inlay #b98a2c gold=#e8c878 rough=.42 size=.7"), s.ringcord(3.1, .16, GILT, twist=True), s.ringcord(h * .985, .18, "gold", twist=True)]
    P.append(aim(join([aigrette(4, trim, 20)] + [feather(19 - abs(i) * 2.2, 3.4, .16, trim, seed=i + 9, point=.2).rot("x", -i * 11).move(0, i * .5, -abs(i) * .3) for i in range(-3, 4)]), s.at(0, h * .75, .4), (0, 0, 1) + s.normal(0, h * .7) * .12, (1, 0, 0)))
    if fan_:
        P += [aim(plume(25, 10, .8, 420, trim, seed=i).rot("z", 180), s.at(i * 14, h * .97, -.3), (-.25, i * .16, 1), (1, i * .2, 0)) for i in (-1, 0, 1)]
    P.append(brooch(1.7, "#7a0f18").xf(s.frame(0, h * .70, .3)))
    return P, dict(front=6.0, side=4.6, back=2.2)


# ---------------------------------------------------------------- lambskin and fur
def wool(s, n=5200, L=.7, color="#16130f", curl=.35, lift=1.0, r=.045, u0=0, u1=99, seed=0, seg=3):
    """short woolly curls on a Shell, breaking up its outline"""
    return fur(s, n, L, u0, u1, lift=lift, flow=(.4, .1), r=r, curl=curl, fall=.1, color=color, seed=seed, seg=seg, vary=.5)


@hat("kalpak kuvayi")
def kalpak(fit, color="curl #17140f", trim="cotton #8a1c1c", height=13.5, taper=.93, badge=None, band=(5.6, 4.2, 1.8), dent=.0, lean=3.0, loose=.6, seed=0, puff=.5, gold=None, room=.7, size=.42):
    """lambskin cap with a cloth top (trim). height, taper, dent: hollow of the top, loose: length of the wool, puff: how much it swells"""
    h, k, c = height, taper, hexa(color)
    m = "curl %s size=%s" % (color, size) if color[0] == "#" else color
    s = cap([(1.0, puff * .7, h * .12), (1 - (1 - k) * .4, puff, h * .45, .4), (1 - (1 - k) * .85, puff * .8, h * .85, .8), (k * .985, puff * .4, h * .985, .9), (k * .90, 0, h * 1.0, 1), (k * .90, 0, h * 1.0, 1), (k * .5, 0, h * .99 - dent, 1), (0, 0, h * .985 - dent, 1)], m, fit, band, .22, 3.0, seed, room, tilt=lean)
    e = s.u[int(np.argmax(s.P[:, 0, 2]))]
    lim = h * .99
    P = [s.part(m, u1=lim), s.part(mt(trim, "cotton") if trim else m, u0=lim - .4)]
    if loose:
        P.append(wool(s, int(3800 * h / 12), loose, c, u1=lim, seed=seed))
    if gold:
        for q in (0, 90):
            P += [s.cord([(q + g, lim + .1), (q + g, (lim + s.top) / 2), (q + g, s.top - .1)], .14, gold, off=.12) for g in (0, 180)]
    if badge:
        P.append(plate_badge(badge, 2.0).xf(s.frame(0, h * .5, puff * .3 + .35)))
    return P, dict(front=5.9, side=4.5, back=2.2)


also("kalpak_officer", "kalpak", badge="crescent", gold="gold")
also("qajar", "kalpak", color="curl #14110e", trim=None, height=21.0, taper=.80, dent=2.2, lean=7, puff=.3)
also("qajar_short", "kalpak", color="curl #14110e", trim=None, height=13.0, taper=.88, dent=.8, badge="sun", puff=.3)
also("qajar_tall", "kalpak", color="curl #1a1512", trim=None, height=30.0, taper=.42, lean=9, puff=.2)
also("papakha", "kalpak", color="curl #191512 size=.5", trim="cotton #8a1c1c", height=16.5, taper=1.0, loose=1.5, puff=1.3, gold="gold", lean=5)
also("karakul_round", "kalpak", color="curl #7d6f60 size=.5", trim=None, height=12.0, taper=.92, puff=1.0, loose=.5)
also("durrani_lambskin", "kalpak", color="curl #17140f", trim="cotton #7a1c1c", height=18.0, taper=.72, lean=6, puff=.4)


@hat("telpek")
def telpek(fit, color="#e6decb", trim=None, L=7.5, seed=0, n=5200, puff=3.0):
    """huge shaggy sheepskin hat of the Turkmen; color white, brown or black"""
    s = cap([(1.0, puff * .8, 1.5), (1.0, puff, 6, .4), (.96, puff * .9, 10.5, .7), (.7, puff * .6, 13.0, 1), (.35, 0, 13.6, 1), (0, 0, 13.8, 1)], "fur " + color, fit, (5.4, 4.0, 1.4), .3, 3.0, seed, .8)
    c = hexa(color)
    rng = RNG(seed)
    a, u = s.spots(900, .1, 99, rng)
    return [s.part("fur " + mix_(c, "#201a14", .5)), ringlets(s.at(a, u, -.1), s.normal(a, u) * 1.15 + (0, 0, -.45) + rng.normal(0, .26, (900, 3)), L * rng.uniform(.45, .8, 900), "fur " + c, seed, m=9, seg=4, turns=1.7)], dict(front=5.0, side=3.6, back=1.4)


def ringlets(P, D, L, mat, seed=0, r=.20, coil=.24, m=11, seg=5, fall=.8, turns=2.6):
    """locks of wool as thin twisted tubes"""
    rng = RNG(seed)
    n, t = len(P), np.linspace(0, 1, m)
    d = unit(np.asarray(D)[:, None] * (1 - fall * t)[None, :, None] - np.array([0, 0, 1.0]) * (fall * t)[None, :, None])
    Q = P[:, None] + np.concatenate([np.zeros((n, 1, 3)), np.cumsum((d[:, 1:] + d[:, :-1]) / 2, 1)], 1) * (np.broadcast_to(L, (n,)) / (m - 1))[:, None, None]
    S = unit(np.cross(d, (0.1, .2, 1.0)))
    B = np.cross(d, S)
    ph = rng.uniform(0, 6.3, (n, 1)) + t[None] * 6.3 * turns * rng.uniform(.8, 1.2, (n, 1))
    Q = Q + (S * np.cos(ph)[..., None] + B * np.sin(ph)[..., None]) * (coil * np.minimum(1, t * 5))[None, :, None]
    a = np.arange(seg) * 2 * np.pi / seg
    R = r * rng.uniform(.8, 1.25, (n, 1)) * np.interp(t, (0, .2, .75, 1), (1.0, 1.1, .85, .12))[None]
    V = Q[:, :, None] + (S[:, :, None] * np.cos(a)[:, None] + B[:, :, None] * np.sin(a)[:, None]) * R[..., None, None]
    i = np.arange(n)[:, None, None] * m * seg + np.arange(m - 1)[None, :, None] * seg + np.arange(seg)[None, None]
    j = i - np.arange(seg) + (np.arange(seg) + 1) % seg
    F = np.stack([i, j, j + seg, i + seg], -1).reshape(-1, 4)
    p = Part(V.reshape(-1, 3), F, uv=np.zeros((len(F) * 4, 2)), mat=mat)
    p.at["tint"] = np.repeat(np.repeat((rng.uniform(.8, 1.15, (n, 1)) * (.45 + .65 * t[None] ** .6)).reshape(-1), seg)[:, None], 3, 1) - 1
    return p


def fox(P, seed=0, color="#a5673a", dark="#2c1c14", light="#e3cfae", r=1.5, L=3.0, n=6500, closed=True, **kw):
    """a fox-fur roll along points: reddish hair with dark and light tips"""
    a, b, c_ = (np.array(mat.rgb(x)) for x in (color, dark, light))

    def tn(p, rg):
        q = noise(p, 2.6, seed)[:, None]
        w = np.where(rg.random((len(p), 1)) < .22 + .25 * (q > .3), c_ / a, 1.0) * np.where(rg.random((len(p), 1)) < .20 - .3 * q, .35, 1)
        return np.clip(w, .1, 2.6) * (.85 + .3 * q)
    return boa(P, r, L, n, color, closed, tint=tn, seed=seed, **{**dict(w=.045, seg=2, curl=.03), **kw})


@hat("tymak malakhai")
def tymak(fit, color="cloth pat=stripes,#5a2430:1 kind=velvet", trim="#a5673a", height=14.5, flaps=True, up=False, flap=15.0, back=17.0, seed=0, point=True, fur_l=3.4, cloth=None):
    """Kazakh winter hat: pointed cloth crown of four gores, fox fur over the forehead, long ear flaps and neck flap edged with fur. up: flaps tied up"""
    m = mt(color, "velvet")
    h = height
    s = cap([(1.02, .6, 2.0), (1.0, .7, 5.5, .3), (.80, .5, 9.6, .7), (.45, .3, h * .87, 1), (.12, .25, h * .985, 1), (0, 0, h, 1)] if point else [(1.02, .6, 2.0), (1.02, .8, 6, .3), (.86, .4, 9.8, .7), (.5, 0, 11.6, 1), (0, 0, 12.0, 1)], m, fit, (6.6, 4.8, 2.2), .15, 3.5, seed, .8, tilt=4)
    s = s.push(lambda P, A, U: .28 * (np.abs(np.cos(A * RAD * 2)) ** .5 - .7) * smooth(U, .5, 4))
    P = [s.part(m)] + [s.cord([(q, .5), (q, s.top * .5), (q, s.top - .3)], .13, "gold", twist=False) for q in (45, 135, 225, 315)]
    c = hexa(trim)
    lw = "fur " + c
    if up or not flaps:
        a = np.arange(72) * 5.0
        P.append(fox(s.at(a, 1.4 + 0 * a, 1.0), seed, c, r=1.9, L=fur_l, n=6500, up=s.normal(a, 1.4 + 0 * a), fall=.12, lay=(.3, -.35)))
        if up:
            q = s.at(np.linspace(80, 280, 5), np.full(5, s.top * .62), .2)
            P += [knot(s.P[-1, 0] + s.axis * .2, s.axis, .7, ((.5, 5, 1.2), (-.5, 4, 1.2)), "silk #c8a040", fit)]
        return P, dict(front=5.5, side=4, back=1.6)
    f = lambda a: np.interp(np.abs(((a + 180) % 360) - 180), (60, 72, 88, 108, 128, 150, 180), (flap * .75, flap, flap, flap * .45, back * .45, back * .95, back))
    kw = dict(rows=12, fit=fit, folds=5, fold=.25, flare=.03, hug=.55, gap=1.0, n=66, seed=seed)
    D = drop(lambda a: s.at(a, .7, .25), f, 60, 300, **kw)
    P += [slab(D[::-1], .5, m), slab(D[::-1] * 1.0 - unit((D[::-1] - (Skull.X, 0, 0)) * (1, 1, 0)) * .42, .3, lw)]
    e = np.concatenate([D[:, 0], D[-1, 1:-1], D[::-1, -1]])
    e = path(e, 110)
    P.append(fox(e, seed, c, r=1.05, L=fur_l * .85, n=4200, closed=False, up=unit((e - (Skull.X, 0, 0)) * (1, 1, .02)), fall=.12, lay=(.2, .2)))
    a = np.linspace(-62, 62, 30)
    q = s.at(a, 1.3 + 0 * a, .9)
    P.append(fox(q, seed + 1, c, r=2.0, L=fur_l, n=3000, closed=False, up=s.normal(a, 1.3 + 0 * a), fall=.12, lay=(.1, .25)))
    return P, dict(front=5.0, side=-2, back=-6)


also("tymak_up", "tymak", up=True)
also("ushanka_kazakh", "tymak", color="wool #5a5648", trim="#6a5a48", point=False, up=True)


@hat("borik")
def borik(fit, color="cloth pat=arabesque,#5a1c3a,#d9ac4a gold=1 kind=velvet size=.8", trim="#4a2c1c", height=10.8, seed=0, L=2.4, tuft=None):
    """round cap with a fur brim; tuft: owl feathers on top"""
    m = mt(color, "velvet")
    s = cap([(1.02, .4, 2.0), (1.02, .7, 5.0, .3), (.86, .5, 8.6, .7), (.45, 0, height * .97, 1), (0, 0, height, 1)], m, fit, (6.2, 4.8, 2.4), .08, 3.5, seed, .7, tilt=2)
    s = s.push(lambda P, A, U: .22 * (np.abs(np.cos(A * RAD * 3)) ** .5 - .7) * smooth(U, .5, 4))
    a = np.arange(72) * 5.0
    P = [s.part(m)] + [s.cord([(q, .5), (q, s.top * .5), (q, s.top - .3)], .12, "gold") for q in range(30, 360, 60)]
    P += [boa(s.at(a, 1.1 + 0 * a, .8), 1.75, L, 6000, hexa(trim), up=s.normal(a, 1.1 + 0 * a), fall=.1, lay=(.5, -.25), seed=seed), on_top(s, finial("button", 2, .45, "gold"))]
    if tuft:
        P += [aim(feather(9, 2.6, color="#d8ccb0", bars="#6a4a30", seed=i), s.P[-1, 0] + s.axis * .3, s.axis + (0, (i - 1) * .35, 0), (1, 0, 0)) for i in range(3)]
    return P, dict(front=5.2, side=3.8, back=1.8)


@hat("felt_kalpak ak_kalpak")
def felt_kalpak(fit, color="felt #e8e1d0", trim="velvet #15120f", height=20.0, brim=6.0, split=(0,), ornament=True, tassel_=True, seed=0, top=.46, lean=3, square=.35):
    """tall hat of four felt panels; brim turned up, black inside, slit in front"""
    m, b = mt(color, "felt"), mt(trim, "velvet")
    h = height
    s = cap([(1.0, .2, 3), (.96, .3, 7.5, .4), (.84, .2, h * .62, .8), (top * 1.12, 0, h * .93, 1), (top * .8, 0, h * .99, 1), (0, 0, h, 1)], m, fit, (5.8, 4.4, 2.0), .12, 4, seed, .7, tilt=lean)
    s = s.push(lambda P, A, U: square * (np.abs(np.cos(A * RAD * 2 + .785)) - .75) * smooth(U, 2, 9) * 1.6 * (1 - .6 * smooth(U, h * .85, h)))
    P = [s.part(m)] + [s.cord([(q, 1), (q, h * .5), (q, h * .92), (q, s.top - .2)], .16, b, off=.05) for q in (0, 90, 180, 270)]
    if ornament:
        for q in (45, 135, 225, 315):
            for sg in (-1, 1):
                w = [(q + sg * a, h * .52 + z) for a, z in ((0, -2.6), (1, .2), (6, 2.6), (13, 2.8), (15, .6), (10, -.6), (7.5, .9), (9.5, 1.6))]
                P.append(s.cord(w, .17, b, off=.04, n=30))
    c = cuff(s, lambda a: brim * (1 + .12 * np.cos(a * RAD)), 1.9, .25, .4, b, [(q, 16) for q in split])
    P += [c, tube(c.grid[-1], .2, 6, m)]
    if b.startswith("fur"):
        P += [pelt(c.grid[:, :-1], 7000, 1.7, hexa(b), seed=seed), pelt(c.grid[::-1, :-1], 2500, 1.4, hexa(b), seed=seed + 1)]
    if tassel_:
        P.append(on_top(s, finial("button", 2, .4, b)))
        P.append(tassel(7, .5, hexa(b), cord=0).move(s.P[-1, 0] + s.axis * .3 + (.2, 3.0, .2)))
        P.append(tube(path([s.P[-1, 0] + s.axis * 1.2, s.P[-1, 0] + s.axis * 1.3 + (0, 1.8, 0), s.P[-1, 0] + s.axis * .3 + (.2, 3.0, .2)], 9), .12, 6, b))
    return P, dict(front=6.0, side=4.6, back=2.4)


also("kazakh_felt", "felt_kalpak", split=(0, 180), height=17, brim=7.5, top=.3)
also("kazakh_cone", "felt_kalpak", color="cloth #7a2030 kind=velvet", trim="fur #4a2c1c", split=(), height=21, brim=7.0, top=.10, square=.12, ornament=False)


@hat("naderi jazayerchi")
def naderi(fit, color="felt #7a1f1a", trim="cotton #e4dcc8", height=19.0, points=4, wrap=True, seed=0):
    """Nader Shah's felt cap with four peaks, a cloth wound round it"""
    m, h = mt(color, "felt"), height
    s = cap([(1.0, .1, 4), (1.0, .4, h * .5, .4), (1.04, .6, h * .78, .8), (1.0, .4, h * .82, .8), (.8, 0, h * .74, .9), (.4, 0, h * .66, 1), (0, 0, h * .64, 1)], m, fit, crumple=.08, n=96, tilt=2)
    pk = np.abs(np.cos(np.arange(96) * 2 * np.pi / 96 * points / 2)) ** 2.2
    w = np.exp(-((np.arange(len(s.P)) - int(np.argmax(s.P[:, 0, 2]))) / 2.6) ** 2)
    s.P = s.P + s.axis * (pk[None] * w[:, None] * 3.6)[..., None]
    s.measure()
    P = [s.part(m)]
    if wrap:
        W = Wind(Wind.over(fit, (.9, .9, .9, 2.0)), mat=gathered(trim))
        for q in coils(5, 8, 24, 4, 13, 6, w=4.6, rng=RNG(seed)):
            W.lap(q["way"], q["w"], .5, 3, .3, seed=int(q["way"][0] * 5) + seed)
        P += W.done()
    return P, dict(front=5, side=3.4, back=2)


# ---------------------------------------------------------------- soft caps of cloth
@hat("topi kofia_low")
def topi(fit, color="cloth pat=kofia kind=cotton", trim=None, height=9.6, taper=.95, flat=True, stitched=0, band=(6.4, 5.0, 2.6), seed=0, edge=None):
    """low round embroidered cap"""
    m, h, k = mt(color, "cotton"), height, taper
    s = cap([(1 - (1 - k) * .5, .1, h * .5, .3), (k, .05, h * .9, .5), (k * .97, 0, h * .97, .6), (k * .90, 0, h, .6), (k * .5, .2, h * 1.03, .8), (0, 0, h * 1.05, 1)] if flat else
            [(.99, .1, h * .5, .2), (.86, .1, h * .82, .4), (.5, .1, h * .98, .8), (0, 0, h * 1.02, 1)], m, fit, band, .12, 3.5, seed, .45, tilt=1)
    P = [s.part(m)]
    P.append(s.ringcord(.15, .13, mt(edge, "silk") if edge else m))
    if stitched:
        P += [s.cord([(q, .2), (q, s.top * .5), (q, s.top - .2)], .07, "silk #c8b070") for q in range(0, 360, 360 // stitched)]
    return P, dict(front=6.8, side=5.3, back=3.0)


also("kofia", "topi", height=10.6, taper=.93, band=(6.0, 4.7, 2.4))
also("kofia_tall", "topi", color="cotton #e9e3d6", height=13.5, taper=.88, band=(5.8, 4.5, 2.2))
also("tubeteika", "topi", color="cloth pat=boteh,#17181c,#ece6da,#ece6da,#ece6da size=.8", flat=False, height=10.2)
also("peci songkok", "topi", color="velvet #121114", height=10.6, taper=.94, band=(6.0, 4.8, 2.4))
also("indian_topi", "topi", color="velvet #17151c", trim=None, height=10.8, taper=.96, edge="gold")
also("pillbox kilmarnock", "topi", color="wool #1c2a24", height=9.8, taper=1.0, edge="#8a1c1c")


@hat("gandhi_cap")
def gandhi(fit, color="cotton #ebe6da", trim=None, height=9.5, seed=0, sharp=1.0):
    """folded cap of homespun cotton, pointed in front and behind"""
    m, h = mt(color, "cotton"), height
    s = cap([(1.0, .1, h * .4), (.97, .1, h * .8, 0), (.93, 0, h * .98), (.80, -.8, h * .93), (.45, -1.4, h * .93), (0, 0, h * .97)], m, fit, (6.2, 5.0, 2.4), .10, 3.0, seed, .45, relax=9)
    r = np.linspace(0, 1, len(s.P))[:, None]
    a = np.arange(s.P.shape[1]) * 2 * np.pi / s.P.shape[1]
    s.P[..., 1] *= 1 - .35 * smooth(r, .45, 1) * np.abs(np.cos(a)) ** 3
    s.P += s.axis * (1.6 * sharp * smooth(r, .3, .8) * np.abs(np.cos(a)) ** 8)[..., None]
    s.measure()
    return [s.part(m), s.belt(.05, h * .62, .12, m, sink=.02)], dict(front=6.6, side=5.3, back=2.8)


@hat("karakul jinnah")
def karakul(fit, color="curl #6f6a66 size=.42", trim=None, height=11.0, seed=0):
    """folding lambskin cap, higher in front (Afghan court, India)"""
    h, m = height, color
    s = cap([(1.0, .3, h * .4), (.97, .3, h * .85, .1), (.92, .1, h, .1), (.80, -.6, h * .93, .1), (.4, -.8, h * .92, .1), (0, 0, h * .95, .1)], m, fit, (6.0, 4.6, 2.2), .15, 3.0, seed, .6, relax=8)
    r = np.linspace(0, 1, len(s.P))[:, None]
    a = np.arange(s.P.shape[1]) * 2 * np.pi / s.P.shape[1]
    s.P[..., 1] *= 1 - .30 * smooth(r, .5, 1) * np.cos(a) ** 2
    s.P += s.axis * (smooth(r, .3, .85) * (1.2 * np.cos(a) ** 6 + 1.4 * np.cos(a)))[..., None]
    s.measure()
    return [s.part(m), wool(s, 3600, .5, hexa(m), u1=h * 1.05)], dict(front=6.4, side=4.9, back=2.6)


@hat("pakol")
def pakol(fit, color="wool #8a7354", trim=None, seed=0, rolls=3):
    """flat woollen cap with a rolled edge (Chitral, Nuristan)"""
    m = mt(color, "wool")
    s = cap([(1.02, .2, 3.6, .2), (1.10, .5, 4.6, .4), (1.12, .4, 5.4, .6), (1.0, .2, 6.6, .8), (.6, 0, 9.4, 1), (0, 0, 9.9, 1)], m, fit, (6.6, 5.4, 3.6), .15, 3.0, seed, .5, tilt=2)
    P = [s.part(m)]
    a = np.arange(72) * 5.0
    for i in range(rolls):
        r = 1.0 - .1 * i
        q = s.at(a, .5 + i * 1.35 + .12 * noise(np.stack([np.cos(a * RAD) * 2, np.sin(a * RAD) * 2], 1), 1, i + seed), .55 + .28 * (i % 2))
        P.append(tube(q, r * (1 + .06 * noise(q, 2.5, i)), 12, m, closed=True))
    return P, dict(front=6.4, side=5.2, back=3.4)


@hat("pahlavi")
def pahlavi(fit, color="wool #6a5f45", trim="leather #1c1410", height=11.5, badge="sun", band=(6.2, 4.8, 2.6), peak=5.2, drop_=18, flare=1.0, top=None, seed=0, braid_=None, strap_=True, stiff=.05):
    """round cap with a stiff top and a leather peak (Pahlavi hat, kepi-like caps)"""
    m, h, k = mt(color, "wool"), height, flare
    s = cap([(1.0, .05, h * .4, .2), ((1 + k) / 2, .05, h * .8, .4), (k, .05, h, .5), (k, .05, h, .5), (k * .5, 0, h + .3, .7), (0, 0, h + .35, 1)], m, fit, band, stiff, 5, seed, .5, tilt=1)
    P = [s.part(m), s.ringcord(h * 1.0, .12, m)]
    if top:
        P.append(s.part(mt(top, "wool"), u0=h * 1.02))
    P.append(s.belt(.05, 3.2, .12, mt(braid_ or color, "wool"), sink=.02))
    P += peak_(s, peak, drop_, trim, fit)
    if strap_:
        P.append(strap(s.path([(-62, .7), (-30, .9), (0, 1.0), (30, .9), (62, .7)], 26, .22), .9, .15, trim))
        P += [ball(.45, "brass", 10, (.5, 1, 1)).xf(s.frame(q, .7, .3)) for q in (-63, 63)]
    if badge:
        P.append(plate_badge(badge, 1.9).xf(s.frame(0, h * .62, .15)))
    return P, dict(front=6.6, side=5.2, back=3.0)


def peak_(s, L=5.0, down=20, mat_="leather #1c1410", fit=(1, 1), a=58, t=.28, u=.25, bow=.8, edge=True):
    """the peak of a cap: L long, sloping down so many degrees, from -a to a round the front"""
    x = np.linspace(-a, a, 31)
    root = s.at(x, u, -.25)
    b = np.cos(x / a * np.pi / 2)
    out_ = unit((s.at(x, u, 0) - s.o) * (1, 1, 0))
    d = unit(np.array([1.0, 0, 0]) * .72 + out_ * .28)
    dz = -math.tan(down * RAD)
    P = []
    for q in np.linspace(0, 1, 9):
        r = L * (b ** .62) * q
        P.append(root + d * r[:, None] + np.stack([0 * x, 0 * x, dz * r - bow * (np.abs(x) / a) ** 2 * q * .9 - .06 * r ** 1.5 * .3], 1))
    P = np.array(P)
    out = [slab(P, t, mat_, True)]
    if edge:
        out.append(tube(P[-1][1:-1], t * .72, 6, mat_))
    return out


# ================================================================ helmets: Middle East, Central and South Asia
def two(s, outer, inner="leather #3a2618"):
    """a helmet shell with its lining"""
    return [s.part(outer, u0=-.02), s.part(inner, u1=0)]


def rib(s, a, u0=.2, u1=None, w=1.2, t=.22, mat=GILT, w1=None, n=16, bend=0.0):
    """a flat strip running up the shell at the angle a"""
    u = np.linspace(u0, s.top - .2 if u1 is None else u1, n)
    x = np.array([-1, -1, -.55, 0, .55, 1, 1.0])
    y = np.array([-.1, .5, .95, 1, .95, .5, -.1]) * t
    ww = np.linspace(w, w if w1 is None else w1, n) / 2
    c = s.at(a + bend * np.linspace(0, 1, n) ** 2, u)
    N = s.normal(np.full(n, a), u)
    T = unit(np.gradient(c, axis=0))
    S = unit(np.cross(T, N))
    return sheet((c[:, None] + S[:, None] * (x[None] * ww[:, None])[..., None] + N[:, None] * y[None, :, None]).transpose(1, 0, 2), mat, False, False)


def studs(s, places, r=.28, mat=GILT, off=.05, h=.7):
    """round-headed nails at places (a, u) on the shell"""
    a, u = np.asarray(places, float).T
    return rivets(s.at(a, u, off), r, mat, s.normal(a, u), h)


def nasal(s, up=5.4, down=6.4, w=.62, mat_="steel", off=1.15, leaf=1.15, trim=GILT, u=1.0, tip=1.05):
    """sliding bar in front of the nose with its bracket and screw"""
    p = s.at(0, u, 0) + (off, 0, 0)
    X = path(np.array([(0, -.12, 0), (.55, .05, 0), (1, .36, 0), (.62, .66, 0), (.16, .86, 0), (0, 1.0, 0), (-.16, .86, 0), (-.62, .66, 0), (-1, .36, 0), (-.55, .05, 0)]), 40, True)[:, :2]
    P = [box(.26, w, up + down, mat_, .07).move(0, 0, (up - down) / 2), box(.10, w * .3, up + down - 1, trim).move(.12, 0, (up - down) / 2)]
    for k, L, z, sg in ((tip, 3.0, -down + 1.2, -1), (leaf, 3.4, up - .8, 1)):
        if k:
            P += [plate(X * (k, L * sg), .24, mat_, bevel=.05, plane="yz").move(0, 0, z), plate(X * (k * .55, L * .6 * sg) + (0, .16 * L * sg), .30, trim, bevel=.04, plane="yz").move(0, 0, z)]
    P += [box(.75, w + .6, .8, trim, .1).move(-.1, 0, .1), box(off + .3, .5, .45, trim, .08).move(-off / 2 - .15, 0, .1), ball(.30, trim, 10, (.5, 1, 1)).move(0, w / 2 + .72, .1), ball(.16, trim, 8).move(0, w / 2 + .42, .1)]
    return join(P).move(p)


def tuft(p, axis=(0, 0, 1), L=9.0, color="#a3201c", n=420, open=.55, rise=.45, w=.045, seed=0, fall=1.0, ring_=.2, tip=None):
    """horsehair or silk that springs from a point and falls round it like a fountain (helmet and hat tassels)"""
    rng = RNG(seed + 4)
    a = rng.uniform(0, 6.3, n)
    F = frame(axis)
    R = F[:, 1] * np.cos(a)[:, None] + F[:, 2] * np.sin(a)[:, None]
    q = rng.uniform(.35, 1.0, (n, 1))
    D = R * open * q + unit(axis) * (rise * (1.15 - q) + rng.normal(0, .08, (n, 1)))
    return strands(np.asarray(p, float) + R * ring_ * q, D, L * rng.uniform(.75, 1.05, n), R + unit(axis) * .4, w, 8, fall, .02, "fur " + color, seed, root=.6, tip=1.1)


def sockets(s, angles=(26, -26), u=2.4, L=5.5, r=.5, mat_=GILT, plume_=None, lean=.18, Lp=22):
    """plume holders on the front of a helmet; plume_: colour, ('ostrich'|'aigrette'|'feather', colour)"""
    P = []
    for i, a in enumerate(angles):
        p, n = s.at(a, u, .1), s.normal(a, u)
        d = unit(s.axis + n * lean)
        P.append(aim(finial("tube", L, r, mat_), p + n * r * .9, d, n))
        P += [box(.5, r * 2.6, .5, mat_, .1).xf(s.frame(a, u + .6, .3))]
        if plume_:
            k, c = plume_ if isinstance(plume_, tuple) else ("ostrich", plume_)
            q = plume(Lp, 9, .8, 380, c, seed=i).rot("z", 180) if k == "ostrich" else aigrette(Lp * .75, c, 60, .12, seed=i) if k == "aigrette" else feather(Lp, 3.6, color=c, seed=i)
            P.append(aim(q, p + n * r * .9 + d * (L - 1.0), d, n))
    return P


def aventail(s, front=1.2, side=12.0, back=14.0, teeth=26, zig=2.0, mat_="mail", hem=None, a_face=48, u=.35, fit=(1, 1), folds=8, fold=.4, seed=0, gap=.75, hang_=None):
    """mail skirt all round a helmet: short over the eyes, long at the sides and behind, lower edge in points"""
    def L(a):
        d = np.abs((a + 180) % 360 - 180)
        base_ = np.interp(d, (0, a_face - 6, a_face + 7, 110, 180), (front, front, side, side, back))
        return base_ + zig * (np.abs(((a * teeth / 360) % 1) - .5) * 2 - .5) * np.minimum(1, base_ / 4)
    P = drape(lambda a: s.at(a, u, -.12), L, None, None, .16, mat_, border=(hem[0], hem[1]) if hem else None, n=teeth * 6, rows=16, fit=fit, folds=folds, fold=fold, flare=.05, hug=.5, gap=gap, seed=seed)
    return P


@hat("kulah_khud")
def kulah_khud(fit, color="inlay #7d7b78 gold=#d3a24a size=1.1", trim=GILT, plume_=("ostrich", "#1c1a1c"), height=10.6, mail_="mail #8f8c86 size=.62", spike=8.0, nose=True, face=False, seed=0, low=0.0, hem="mail #b08a48 size=.62"):
    """round steel bowl with gold inlay, spike, two plume tubes, sliding nose bar and mail with pointed edge (Persia, India)"""
    h = height
    s = cap([(1.0, .12, h * .24, .15), (.965, .15, h * .5, .35), (.80, .1, h * .76, .7), (.46, 0, h * .94, 1), (0, 0, h, 1)], color, fit, (5.9, 4.6, 2.4), 0, room=.8, tilt=1, per=5)
    P = two(s, color) + [s.belt(.0, 2.6, .10, "inlay #8a8884 gold=#e0b45a size=.65 rough=.3", sink=.03), s.ringcord(.05, .16, trim, off=.02), s.ringcord(2.7, .10, trim, off=.06)]
    P += [on_top(s, finial("spike", spike, .55, "steel")), on_top(s, lathe([(2.6, -.35), (2.5, -.12), (1.6, .15), (.8, .25), (0, .3)], 28, trim))]
    P += [aventail(s, 1.0, 11.5, 14.5, 22, 2.6, mail_, (1.4, hem) if hem else None, fit=fit, seed=seed)]
    P += sockets(s, plume_=plume_, u=2.9, mat_=trim)
    if nose:
        P.append(nasal(s, trim=trim))
    if face:                                                     # the bowl embossed as a face with horns
        pass
    return P, dict(front=6.0, side=2, back=-3)


@hat("top indian_top")
def top(fit, color="steel #8e8c88 wear=.4", trim=GILT, plume_=None, height=8.6, spike=5.0, bun=0.0, ribs=4, nose=1.9, mail_="mail #8f8c86 size=.62", mix="mail #b08a48 size=.62", seed=0, pads=True):
    """Indian helmet: shallow bowl with ribs, broad nose guard, mail woven with brass rings in stripes. bun: height of the hump for a Sikh's hair knot"""
    h = height
    r = [(1.0, .12, h * .24, .1), (.95, .15, h * .55, .3), (.74, .1, h * .82, .6), (.40, 0, h * .96, 1)]
    r += [(.36, 0, h * .98 + bun * .2, 1), (.38, 0, h + bun * .55, 1), (.28, 0, h + bun * .88, 1), (0, 0, h + bun, 1)] if bun else [(0, 0, h, 1)]
    s = cap(r, color, fit, (6.0, 4.8, 2.8), 0, room=.8, tilt=0, per=5)
    P = two(s, color) + [s.belt(0, 1.9, .14, trim, sink=.03), s.ringcord(.05, .15, trim, off=.02)]
    P += [rib(s, 45 + i * 360 / ribs, 1.9, s.top * (.95 if not bun else .72), 1.3, .16, trim, .5) for i in range(ribs)] if ribs else []
    P += [on_top(s, finial("lotus" if spike < 6 else "spike", spike, .55, trim))]
    P += [aventail(s, .9, 11.0, 15.0, 18, 3.0, mail_, (2.6, mix) if mix else None, fit=fit, seed=seed, u=.3)]
    if pads:                                                     # quilted cloth under the mail
        P.append(drape(lambda a: s.at(a, .15, -.4), lambda a: np.interp(np.abs(a - 180), (0, 70, 122), (15, 11.5, 10.5)), 58, 302, .35, "cloth pat=flowers,#7a1a20,#c8963a,#e8d8a8 size=.6 kind=silk", fit=fit, fold=.2, gap=.35, flare=.05))
    P += sockets(s, (0,) if nose == 0 else (24, -24), plume_=plume_, u=2.0, mat_=trim, L=4.2) if plume_ else []
    if nose:
        P.append(nasal(s, 5.2, 6.4, 1.0, color, trim=trim, tip=nose, leaf=1.9))
    return P, dict(front=6.0, side=2, back=-3)


also("sikh_top", "top", color="inlay #8a8886 gold=#d3a24a size=1.0", bun=6.5, spike=3.5, ribs=0, height=8.8, plume_=("aigrette", "#1a181a"))
also("deccan_top", "top", color="steel #6f6c68 wear=.45", height=10.0, spike=7, ribs=8, mix=None)
also("rajput_top", "top", height=9.2, ribs=6, spike=7, plume_=("aigrette", "#1a181a"))


@hat("durrani_helmet afghan_helmet")
def durrani_helmet(fit, **kw):
    P, c = kulah_khud(fit, **{**dict(color="steel #4c4a4a wear=.4", plume_=("ostrich", "#7a1c1c"), hem=None), **kw})
    s = cap([(1.0, .12, 2.6, .15), (.965, .15, 5.3, .35), (.80, .1, 8.1, .7), (.46, 0, 10, 1), (0, 0, 10.6, 1)], "", fit, (5.9, 4.6, 2.4), 0, room=.8, tilt=1, per=5)
    return P + [rib(s, a, 2.6, s.top - 1.2, 1.0, .16, GILT, .4) for a in range(0, 360, 45)], c


@hat("turban_helmet")
def turban_helmet(fit, color="steel #8b8985 wear=.4", trim=GILT, flutes=30, spiral=38, height=24.0, plume_=None, mail_="mail #8f8c86 size=.68", seed=0):
    """big fluted helmet worn over a turban, edge cut out over the eyes, mail over the whole face (Turkmen, early Ottoman)"""
    h = height
    s = cap([(1.0, .8, 2.2, .2), (1.02, 1.6, 5.6, .5), (1.02, 1.9, 9.0, .8), (.86, 1.6, 12.8, 1), (.52, 1.0, 16.0, 1), (.22, .4, 18.6, 1), (.09, .1, h * .9, 1), (0, 0, h * .92, 1)], color, fit, (4.6, 4.0, 1.6), 0, n=flutes * 8, room=1.0, tilt=0, per=5)
    lo = s.top * .30
    s = s.push(lambda P, A, U: .42 * (np.abs(np.sin((A + spiral * smooth(U, 4, s.top * .8)) * RAD * flutes / 2)) ** .7 - .5) * smooth(U, 4.2, 6.5) * (1 - smooth(U, s.top * .62, s.top * .82)))
    eye = lambda a: 2.0 * np.exp(-((np.abs((a + 180) % 360 - 180) - 27) / 14.0) ** 4)
    P = s.P.copy()                                               # arches over the eyes
    A = np.arange(P.shape[1]) * 360 / P.shape[1]
    k = (1 - smooth(s.u, 0, 3.4))[:, None] * eye(A)[None]
    s.P = P + s.axis * k[..., None]
    s.measure()
    W = two(s, color) + [s.belt(.0, 3.4, .12, "inlay #7d7b78 gold=#e0b45a size=.9 rough=.3", sink=.03), s.ringcord(.05, .18, trim, off=.03), s.ringcord(3.5, .13, trim, off=.06), on_top(s, finial("ball", 3.4, .5, trim))]
    e2 = lambda a: 4.6 * np.exp(-((np.abs((a + 180) % 360 - 180) - 27) / 15.0) ** 4)
    W.append(drape(lambda a: s.at(a, .25, -.15) - np.stack([0 * a, 0 * a, e2(a)], 1), lambda a: 17.0 - e2(a), None, None, .16, mail_, n=120, rows=22, fit=fit, folds=9, fold=.45, flare=.03, hug=.35, gap=.9))
    W.append(plate_badge("disc", .9, trim).xf(s.frame(0, 3.4, .1)))
    return W, dict(front=5, side=-8, back=-8)


@hat("chichak sipahi_helmet")
def chichak(fit, color="steel #a07c3c wear=.5 rough=.34", trim=GILT, flutes=24, height=17.0, plume_=None, seed=0, mail_=None):
    """Ottoman helmet: fluted cone, peak with sliding nose bar, cheek plates, neck guard of overlapping plates"""
    h, c = height, color
    s = cap([(1.0, .15, 3.0, .15), (.97, .2, 6.0, .4), (.74, .15, 10.0, .8), (.42, 0, 13.4, 1), (.14, 0, 16.2, 1), (0, 0, h, 1)], c, fit, (5.8, 4.6, 2.6), 0, n=flutes * 6, room=.9, tilt=2, per=5)
    s = s.push(lambda P, A, U: .22 * (np.abs(np.sin(A * RAD * flutes / 2)) ** .7 - .5) * smooth(U, 3.4, 4.6) * (1 - smooth(U, s.top * .72, s.top * .95)))
    P = two(s, c) + [s.belt(0, 3.0, .12, "inlay #8a6a34 gold=#efcf85 size=.8 rough=.35", sink=.03), s.ringcord(.05, .16, trim, off=.02), s.ringcord(3.1, .12, trim, off=.06), on_top(s, finial("spike", 4.5, .5, trim))]
    P += peak_(s, 4.4, 14, c, fit, a=54, t=.24)
    P.append(nasal(s, 6.5, 6.0, .9, c, off=3.0, trim=trim, tip=1.2, leaf=1.8, u=.6))
    for sg in (1, -1):                                           # cheek plates
        ln = lambda a: 10.5 * np.sqrt(np.clip(1 - ((np.abs((a + 180) % 360 - 180) - 82) / 21) ** 2, .02, 1)) ** .8 + .8
        kw = dict(a0=62 if sg > 0 else -102, a1=102 if sg > 0 else -62, fit=fit, folds=0, fold=0, hug=.6, flare=0, gap=.7, rows=14, n=24)
        D = drop(lambda a: s.at(a, -.1, .05), ln, **kw)
        P += [slab(D[::-1], .22, c), tube(path(np.concatenate([D[2:, 0], D[-1, 1:-1], D[2:, -1][::-1]]), 60), .14, 6, trim)]
        i, j = np.meshgrid((6, 8, 10), (8, 12, 16), indexing="ij")
        N = unit((D[i, j] - (Skull.X, 0, 0)) * (1, 1, 0)).reshape(-1, 3)
        P.append(rivets(D[i, j].reshape(-1, 3) + N * .1, .28, trim, N, .8))
    P += lames(drop(lambda a: s.at(a, -.1, .1), 10.5, 112, 248, rows=17, fit=fit, folds=0, fold=0, hug=.55, flare=.12, gap=.9, n=40), 4, .2, c, trim)
    P += sockets(s, (180 - 14,), 3.0, 5, .5, trim, plume_, .1, 24) if plume_ else []
    return P, dict(front=6.0, side=1, back=-3)


def lames(D, n=4, t=.2, mat_="steel", rim=None, over=.35, lace=None, out=.22, rim_r=.12, thick=1.0):
    """plates one under the other on a surface from drop(); each lower edge stands out over the next one. rim: wire along the edges; lace: material of the cords or silk covering them"""
    r = len(D)
    P = []
    e = np.linspace(0, r - 1, n + 1)
    N = unit(np.cross(np.gradient(D, axis=0), np.gradient(D, axis=1)))
    N = N * np.sign((N * (D - (Skull.X, 0, 0)) * (1, 1, 0)).sum(-1).mean() or 1)
    for i in range(n):
        a, b = max(0, e[i] - over * (e[1] - e[0]) * (i > 0)), e[i + 1]
        q = np.linspace(a, b, 6)
        k = np.floor(q).astype(int).clip(0, r - 2)
        f = (q - k)[:, None, None]
        X = D[k] * (1 - f) + D[k + 1] * f
        M = unit(N[k] * (1 - f) + N[k + 1] * f)
        X = X + M * (np.linspace(-out * .8, out, 6) + .015 * i)[:, None, None]
        P.append(slab(X[::-1], t, mat_))
        if lace:
            P.append(slab((X + M * (t * .5 + .10))[1:-1][::-1], .12, lace))
        if rim:
            P.append(tube(X[-1], rim_r, 6, rim))
    return P


@hat("mongol steppe_helmet")
def mongol(fit, color="iron #5d5a56 wear=.5", trim=GILT, height=16.5, plates=6, spike=6.0, plume_="#9c1f1c", guard="lamellar", fur_="#4a2f1e", cloth="wool #7a1f1c", seed=0):
    """pointed helmet of riveted plates with a tuft on the spike; neck guard: lamellar, quilt or mail"""
    h = height
    s = cap([(1.0, .15, 3.0, .15), (.96, .25, 6.2, .4), (.76, .2, 9.8, .8), (.46, .05, 13.0, 1), (.20, 0, 15.4, 1), (0, 0, h, 1)], color, fit, (5.8, 4.6, 2.6), .04, 3, seed, .9, tilt=2, per=5)
    P = two(s, color)
    P += [rib(s, i * 360 / plates + 30, .2, s.top - 1.0, 1.9, .16, color, .5) for i in range(plates)]
    P.append(studs(s, [(i * 360 / plates + 30 + sg * 1.0 * (1 - u / s.top), u) for i in range(plates) for u in np.arange(3.2, s.top - 1.5, 1.7) for sg in (-3.6, 3.6)], .16, trim, .14))
    P += [s.belt(0, 2.4, .18, trim, sink=.03), studs(s, [(a, 1.2) for a in range(0, 360, 15)], .2, "iron", .18)]
    P += peak_(s, 2.6, 6, color, fit, a=40, t=.22)
    P += [on_top(s, finial("spike", spike, .6, trim))]
    if plume_:
        P.append(tuft(s.P[-1, 0] + s.axis * spike * .5, s.axis, 10.5, plume_, 460, seed=seed))
    ln = lambda a: np.interp(np.abs(((a + 180) % 360) - 180), (58, 75, 100, 125, 180), (9.5, 11, 11, 12.5, 13.5))
    D = drop(lambda a: s.at(a, .1, .15), ln, 60, 300, rows=21, fit=fit, folds=0, fold=0, hug=.5, flare=.12, gap=1.0, n=60, seed=seed)
    P += [slab(D[::-1] - unit((D[::-1] - (Skull.X, 0, 0)) * (1, 1, 0)) * .30, .3, cloth)]
    if guard == "lamellar":
        P += scales(D, 7, 44, color, "leather #2a1810")
    elif guard == "mail":
        P.append(slab(D[::-1], .16, "mail"))
    else:
        P.append(slab(D[::-1], .5, "quilt %s size=.3" % hexa(cloth)))
        P.append(studs_on(D, 5, 16, .3, trim))
    if fur_:
        e = path(np.concatenate([D[:, 0], D[-1, 1:-1], D[::-1, -1]]), 100)
        P.append(boa(e, .75, 1.3, 4500, fur_, False, up=unit((e - (Skull.X, 0, 0)) * (1, 1, .02)), fall=.1, seed=seed))
    return P, dict(front=6.0, side=0, back=-4)


def grid_at(D, i, j):
    """point and outward normal on a surface from drop() at the shares i (down) and j (round)"""
    r, c = D.shape[:2]
    X = D.transpose(1, 0, 2)
    N = unit(np.cross(np.gradient(D, axis=1), np.gradient(D, axis=0)))
    N = N * (1 if (N * (D - (Skull.X, 0, 0)) * (1, 1, 0)).sum(-1).mean() > 0 else -1)
    q = np.clip(np.asarray(i) * (r - 1), 0, r - 1.001), np.clip(np.asarray(j) * (c - 1), 0, c - 1.001)
    a, b = q[0].astype(int), q[1].astype(int)
    u, v = (q[0] - a)[..., None], (q[1] - b)[..., None]
    f = lambda T: (T[a, b] * (1 - v) + T[a, b + 1] * v) * (1 - u) + (T[a + 1, b] * (1 - v) + T[a + 1, b + 1] * v) * u
    return f(D), unit(f(N)), unit(f(np.gradient(D, axis=0)))


def studs_on(D, rows=5, cols=16, r=.3, mat_=GILT, off=.25, stagger=True, h=.7, edge=.08):
    """nails in rows on a surface from drop()"""
    i, j = np.meshgrid(np.linspace(edge, 1 - edge, rows), np.linspace(edge * .6, 1 - edge * .6, cols), indexing="ij")
    j = np.clip(j + (np.arange(rows) % 2)[:, None] * (.5 / cols if stagger else 0), .02, .98)
    p, n, _ = grid_at(D, i, j)
    return rivets((p + n * off).reshape(-1, 3), r, mat_, n.reshape(-1, 3), h)


def scales(D, rows=7, cols=44, mat_="iron", lace="leather #2a1810", t=.12, off=.12, round_=.35):
    """small overlapping plates laced in rows (lamellar armour) on a surface from drop()"""
    P = []
    i = (np.arange(rows) + .5) / rows
    j = (np.arange(cols) + .5) / cols
    I, J = np.meshgrid(i, j, indexing="ij")
    p, n, d = grid_at(D, I, J)
    sd = unit(np.cross(d, n))
    w = np.linalg.norm(np.diff(p, axis=1), axis=2)
    w = np.concatenate([w, w[:, -1:]], 1) * .60
    L = np.linalg.norm(np.diff(D, axis=0), axis=2).sum(0).mean() / rows * .66
    o = np.array([(-1, 1), (1, 1), (1, -1 + round_), (.55, -1), (-.55, -1), (-1, -1 + round_)], float)       # across, up
    k = len(o)
    c = p[..., None, :] + sd[..., None, :] * (o[:, 0] * w[..., None])[..., None] - d[..., None, :] * (o[:, 1] * L)[..., None] + n[..., None, :] * (off + .07 * o[:, 0] - .10 * o[:, 1])[..., None]
    f, b = c + n[..., None, :] * t / 2, c - n[..., None, :] * t / 2
    m = rows * cols
    V = np.concatenate([f, b], 2).reshape(-1, 3)
    q = np.arange(m)[:, None] * 2 * k
    F1 = q + np.arange(k)[::-1]
    S = np.stack([q + np.arange(k), q + (np.arange(k) + 1) % k, q + (np.arange(k) + 1) % k + k, q + np.arange(k) + k], -1).reshape(-1, 4)
    lv = np.concatenate([F1.ravel(), S.ravel()])
    fs = np.concatenate([np.arange(m) * k, m * k + np.arange(len(S) + 1) * 4])
    pl = Part(V, lv=lv, fs=fs, uv=np.zeros((len(lv), 2)), mat=mat_, smooth=False)
    P.append(pl)
    if lace:
        for r in range(rows):
            for du in (.30, .52):
                a, nn, dd = grid_at(D, np.full(cols * 2, (r + du) / rows), np.linspace(.005, .995, cols * 2))
                P.append(tube(a + nn * (off + t + .04 + .05 * np.where(np.arange(cols * 2) % 2, 1, -.3))[:, None], .085, 4, lace))
    return P


@hat("batyr")
def batyr(fit, color="steel #85827e wear=.45", trim=GILT, height=17.0, spike=11.0, plume_="#7a1c1c", mail_="mail #8f8c86 size=.68", seed=0, ears_=True):
    """Kazakh warrior's helmet: high cone with a long spike, engraved bands, mail"""
    h = height
    s = cap([(1.0, .15, 3.2, .15), (.95, .2, 6.6, .4), (.70, .1, 10.6, .9), (.36, 0, 14.2, 1), (.11, 0, h, 1), (0, 0, h + .2, 1)], color, fit, (5.8, 4.6, 2.6), .03, 3, seed, .9, tilt=2, per=5)
    P = two(s, color) + [s.belt(0, 2.8, .14, "inlay #6d6b68 gold=#d9ac50 size=.8", sink=.03), s.ringcord(.05, .16, trim, off=.02), s.ringcord(2.9, .12, trim, off=.06), s.belt(8.4, 9.6, .12, trim, sink=.03), s.belt(s.top - 3.4, s.top - .4, .12, trim, sink=.03)]
    P += [rib(s, a, 2.9, 8.5, 1.1, .16, trim, .8) for a in range(0, 360, 45)] + [on_top(s, finial("spike", spike, .5, color))]
    P.append(nasal(s, 5.5, 6.2, .9, color, trim=trim))
    P.append(aventail(s, 1.0, 12, 14, 30, .8, mail_, (1.2, "mail #b08a48 size=.68"), fit=fit, seed=seed))
    if plume_:
        P.append(tuft(s.P[-1, 0] + s.axis * spike * .45, s.axis, 10, plume_, 420, seed=seed))
    return P, dict(front=6.0, side=1, back=-4)


@hat("padded_helmet lifida")
def lifida(fit, color="cloth pat=patch,#a3251c,#d9a53a,#e8dcc0,#20242c kind=cotton", trim="iron #6a665f wear=.4", plume_=("#e6ded0", "#1c1a1a", "#a3281e"), metal=True, seed=0, quilt=2.2):
    """quilted helmet of the heavy horse of Sokoto, Bornu and India: thick padding over head, ears and neck, an iron bowl with ostrich feathers"""
    pf = lambda D: 1.7 + .5 * smooth(D[..., 2], .2, 1) + .28 * np.abs(np.sin(np.arctan2(D[..., 1], D[..., 0]) * 18)) ** .6 * (1 - smooth(D[..., 2], .9, 1))
    P = [cowl((58, 1.0, 4.4, 9.0), -12.0, pf, None, t=.6, mat=color, fit=fit, n=144, hug=.35, rows=(16, 18), solid=False)]
    P += [cowl((57.5, 1.05, 4.3, 8.9), -11.9, 1.0, None, t=.6, mat="cotton #d8ccb0", fit=fit, n=72, hug=.35, rows=(10, 12), solid=False)]
    if metal:
        s = cap([(1.0, .35, 2.2, .4), (.93, .35, 4.2, .7), (.66, .2, 6.8, 1), (.26, .1, 8.6, 1), (.08, 0, 9.6, 1), (0, 0, 9.8, 1)], trim, fit, (8.4, 7.4, 5.6), .05, 3, seed, 2.35, tilt=0)
        P += two(s, trim) + [s.belt(0, 1.6, .16, "brass", sink=.03)] + [rib(s, a, 1.4, s.top - .6, 1.2, .18, "brass", .5) for a in (0, 90, 180, 270)] + [on_top(s, finial("tube", 4.0, .8, "brass"))]
        P += [studs(s, [(a, .8) for a in range(0, 360, 15)], .2, "iron", .16)]
        for i, c in enumerate(plume_ or ()):
            d = s.axis + (.25 * math.cos(i * 2.1 + .5), .25 * math.sin(i * 2.1 + .5), 0)
            P.append(aim(plume(21 - i, 9.5, .8, 420, c, seed=i), s.P[-1, 0] + s.axis * 3.2, d, d - s.axis))
    return P, dict(front=6.0, side=-9, back=-9)


also("indian_padded", "lifida", color="cloth pat=flowers,#7a2a20,#c8963a,#e8d8a8 kind=cotton size=.8", metal=False)


# ================================================================ East and South-East Asia: shared shapes
def wide(prof, top=16.5, t=.3, tilt=3.0, n=96, x=-.9, per=4, bumps=None, seed=0, oval=1.06):
    """a hat with its own round shape (cones, broad brims): prof = [(radius, height), ...] from the top down to the rim, heights below 0 = under the top; top: height of its point over the ears"""
    p = np.asarray(prof, float)
    q = refine(np.c_[0 * p[:, 0], p, 0 * p][:, :5], per)[:, 1:3]
    d = unit(np.gradient(q, axis=0))
    m = np.stack([-d[:, 1], d[:, 0]], 1)                         # down and inwards
    m = m * np.sign((m * (0, -1)).sum(1).mean())
    inn = q + m * t
    inn[:, 0] = np.maximum(inn[:, 0], 0)
    inn[0, 0] = 0
    rim = np.stack([q[-1] * .5 + inn[-1] * .5 + d[-1] * t * .35])
    R = np.concatenate([inn[:-1], inn[-1:] - d[-1] * t * .1, rim, q[::-1]])
    a = np.arange(n) * 2 * np.pi / n
    P = np.stack([np.stack([r * np.cos(a) * oval, r * np.sin(a) / oval ** .3, 0 * a + z], 1) for r, z in R])
    if bumps:
        P[..., 2] += bumps * noise(np.concatenate([P[..., :2]], -1), 9.0, seed) * smooth(np.hypot(P[..., 0], P[..., 1]), 4, 12)
    T = rot("y", -tilt)
    o = np.array([x, 0, top])
    s = Shell(P @ T.T + o, len(inn))
    s.axis, s.o, s.T = T[:, 2], o - T[:, 2] * 8, T
    s.measure()
    return s


def headring(fit=(1, 1), band=(5.6, 4.4, 2.4), h=2.6, mat_="basket kind=twill", room=.45):
    """the band inside a broad hat"""
    s = crown([(1, -.12, h), (1, -.12, .1), (1, 0, 0), (1, .12, .1), (1, .12, h)], band, fit, room)
    return s.part(mat_)


def comb(s, n=900, u0=0, u1=None, off=.35, w=.05, m=9, color="#a3201c", seed=0, sway=5.0, over=1.5, a0=0, a1=360, swirl=0.0, clump=0, root=.6, tip=1.1):
    """threads or hair combed from the top of a shell down its slope; u0: where they end (over: cm hanging free beyond the edge), u1: where they start"""
    global SOFT
    rng = RNG(seed + 8)
    n, w = max(120, int(n * DETAIL)), w * (n / max(120, int(n * DETAIL))) ** .55
    SOFT += n * (m - 1) * 2
    a = rng.uniform(a0, a1, (n, 1))
    if clump:
        a = (np.floor(a / 360 * clump) + .5 + rng.normal(0, .22, (n, 1))) * 360 / clump
    t = np.linspace(0, 1, m)[None]
    top = s.top - .05 if u1 is None else u1
    end = u0 - over * rng.uniform(.3, 1.1, (n, 1)) if over else u0 + (top - u0) * .25 * rng.random((n, 1)) ** 2
    U = top - rng.uniform(0, .06, (n, 1)) * (top - u0) * (1 - t) + (end - top) * t
    A = a + swirl * t + sway * np.stack([noise(np.concatenate([a / 40 + 9, t.T[i] + 0 * a], 1), .55, seed) for i in range(m)], 1) * t * 2
    O = off * rng.random((n, 1)) * (.25 + .75 * np.minimum(1, t * 3)) + .05
    X = s.at(A, np.maximum(U, .02), O)
    X = X + np.minimum(U, 0)[..., None] * (np.array([0, 0, 1.0]) * .9 - s.normal(A, 0 * U + .02) * .15)
    N = s.normal(A, np.maximum(U, .02))
    T = unit(np.gradient(X, axis=1))
    W = unit(np.cross(T, N)) * (w * np.clip((1.04 - t) / .2, .15, 1))[..., None]
    V = np.stack([X - W, X + W], 2).reshape(-1, 3)
    o = np.arange(n)[:, None, None] * 2 * m + np.arange(m - 1)[None, :, None] * 2
    p = Part(V, (o + np.array([0, 1, 3, 2])).reshape(-1, 4), uv=np.zeros((n * (m - 1) * 4, 2)), mat="fur " + color)
    c = rng.uniform(.72, 1.25, (n, 1)) * (root + (tip - root) * t ** .6) * (.75 + .4 * O / max(off, .01))
    p.at["tint"] = np.repeat(np.repeat(c, 2, 1).reshape(-1, 1), 3, 1) - 1
    return p


def peacock(L=26.0, eyes=1, seed=0, w=4.6):
    """peacock feather with loose bronze-green barbs and an eye, along +z"""
    rng = RNG(seed + 2)
    n = 330
    t = rng.uniform(.12, .93, n)
    z = t * L
    sd = np.where(rng.random(n) < .5, -1.0, 1.0)
    P = np.stack([-.06 * L * t ** 2, 0 * t, z], 1)
    D = np.stack([rng.normal(0, .15, n), sd * .75, 0 * t + .75], 1)
    a, b, c = (np.array(mat.rgb(x)) for x in ("#4a5a2a", "#1f6a4a", "#7a5a2a"))
    q = rng.random((n, 1))
    tn = (a * q + b * (1 - q)) / a
    out = [strands(P, D, w * .5 * np.interp(t, (.1, .5, .8, .95), (.6, .9, 1.15, .9)), (1, 0, 0), .06, 4, 0, .03, "fur #4a5a2a rough=.4", seed, tn, root=.8), tube(np.stack([-.06 * L * np.linspace(0, .9, 10) ** 2, 0 * np.arange(10), np.linspace(0, .9, 10) * L], 1), np.linspace(.12, .04, 10), 5, "bone #cfc6a4")]
    for i in range(eyes):
        zc = L * (.82 - .20 * i)
        x0 = -.06 * L * (zc / L) ** 2
        for r, k, c_, dx in ((1.55, 1.25, "silk #6a7a2c rough=.35", .02), (1.12, 1.2, "silk #a86a2c rough=.3", .05), (.78, 1.1, "silk #1f8a8a rough=.25", .08), (.42, 1.0, "silk #1a1f5a rough=.2", .11)):
            p = lathe([(0, 0), (r, 0), (r * .96, .03), (0, .05)], 22, c_, sharp=True).rot("y", 90).scale((1, 1, k)).move(x0 + dx, 0, zc)
            out += [p, p.scale((-1, 1, 1), about=(x0, 0, zc))]
    return join(out)


def mon(kind="ring", r=1.6, mat_=GILT):
    """family crest in gold, looking to +x: ring cross three dots star sun leaf"""
    P = []
    a = np.arange(40) * 2 * np.pi / 40
    ring_ = lambda q, w: tube(np.stack([0 * a, np.cos(a) * q, np.sin(a) * q], 1), w, 6, mat_, closed=True)
    disc = lambda y, z, q: lathe([(q, 0), (q * .96, .07), (0, .09)], 18, mat_).rot("y", 90).move(0, y, z)
    if kind in ("ring", "cross", "leaf"):
        P.append(ring_(r, r * .09))
    if kind == "cross":
        P += [box(.12, r * 1.95, r * .34, mat_), box(.12, r * .34, r * 1.95, mat_)]
    if kind == "three":
        P += [disc(math.cos(q) * r * .55, math.sin(q) * r * .55, r * .46) for q in (np.pi / 2, np.pi * 7 / 6, np.pi * 11 / 6)]
    if kind == "dots":
        P += [disc(0, 0, r * .34)] + [disc(math.cos(q) * r * .72, math.sin(q) * r * .72, r * .30) for q in np.arange(6) * np.pi / 3 + .52]
    if kind == "leaf":
        for q in (90, 210, 330):
            l = np.array([(0, .08), (.30, .20), (.46, .46), (.30, .70), (0, .90), (-.30, .70), (-.46, .46), (-.30, .20)]) * r
            P.append(plate(l @ rot("z", q - 90)[:2, :2].T, .1, mat_, bevel=.03, plane="yz"))
    if kind in ("star", "sun"):
        P.append(plate_badge(kind, r, mat_))
    return join(P or [ring_(r, .12)])


def button_top(kind="#a3201c", metal=GILT, r=.75, h=2.2):
    """the ball on a Qing official's hat: stone in a gilt mount"""
    return lathe([(r * 1.9, -.1), (r * 1.8, .15), (r * 1.1, .35), (r * .7, .55), (r * .9, .8), (r * .5, .95)], 20, metal) + ball(r, "coral %s rough=.25" % kind if kind[0] == "#" else kind, 14).move(0, 0, .95 + r * .85) + ball(r * .22, metal, 8).move(0, 0, 1.0 + r * 1.85)


def headband(fit=(1, 1), color="cotton #e8e2d4", w=3.6, band=(7.2, 5.6, 3.4), t=.14, knot_=180, tails=(15, 12), tail_w=3.2, folds=1, seed=0, hooks=None, room=.45, crease=.10, knot_size=1.3, snug=None):
    """a band of cloth tied round the head; knot_: the angle of the knot, None = closed band; -> (parts, Shell of the band)"""
    m = mt(color, "cotton")
    rows = [(1, -.10, w), (1, -.12, w * .5), (1, -.10, 0), (1, .04, 0), (1, t, .10), (1, t + .06, w * .5), (1, t, w - .10), (1, .04, w)]
    s = crown(rows, band, fit, room, relax=30, n=108)
    if snug is not None:                                         # soft cloth follows the skull at every height; snug: cm of hair under it
        from . import hats as _h
        off = refine([tuple(r) + (0,) * (5 - len(r)) for r in rows], 4, .07)[:, 1] + .12 + snug
        P = s.P.copy()
        for _ in range(6):
            q = P.reshape(-1, 3)
            g = _h.grade(q)
            P = P - (g * np.clip(_h.flesh(q) - np.repeat(off, P.shape[1]), -.8, .8)[:, None] * .8).reshape(P.shape)
            P = .5 * P + .25 * (np.roll(P, 1, 1) + np.roll(P, -1, 1))
        q = Shell(P, s.k)
        q.axis, q.o, q.T = s.axis, s.o, s.T
        s = q
    s = s.push(lambda P, A, U: crease * np.sin(U / max(w, .1) * np.pi * 2 * folds + 1.2 * noise(P, 6.0, seed)) * smooth(U, 0, .5) * (1 - smooth(U, w - .5, w)) + .05 * noise(P, 2.5, seed))
    P = [s.part(m)]
    if knot_ is not None:
        p, n = s.at(knot_, w * .5, .1), s.normal(knot_, w * .5)
        P.append(knot(p, n, knot_size, tuple((sg * .5, L, tail_w) for sg, L in zip((1, -1), tails)), m, fit, seed))
    if hooks:
        P += hooks(s)
    return P, s


def sun_disc(s, w, color="#a81c1c", a=0, r=1.5):
    """a printed round patch on a band"""
    b = np.linspace(0, 2 * np.pi, 25)[:-1]
    k = np.linspace(0, 1, 6)
    uu, aa = w * .5 + np.outer(k, np.sin(b)) * r, a + np.degrees(np.outer(k, np.cos(b)) * r / 9.8)
    return sheet(s.at(aa, uu, .075)[::-1], mt(color, "cotton"), True)


def kerchief(fit=(1, 1), color="cotton #e8e2d4", band=(6.0, 4.0, -.5), tie="back", seed=0, fold=.16, folds=11, pad=.7, tails=((.6, 11, 4), (-.5, 8, 4)), roll=.55, flap=0.0, size=1.4, top=.5):
    """a cloth laid over the whole head and tied. tie: back, front, side or None; roll: thickness of the twisted edge; flap: cm hanging down behind"""
    m = gathered(color) if color[0] == "#" else color
    s = cap([(1.0, .25, 3.0), (.97, .3, 6.0, .1), (.74, .2, 8.9 + top * .5, .4), (.36, 0, 10.3 + top, .8), (0, 0, 10.8 + top, 1)], m, fit, band, .12, 3, seed, pad, relax=12, n=108)
    tz = dict(back=180, front=0, side=62).get(tie, 180)

    def fn(P, A, U):                                             # folds run towards the knot
        d = np.abs((A - tz + 180) % 360 - 180)
        q = np.sin(U * 1.15 + d * RAD * 1.2 + 1.6 * noise(P, 5.0, seed)) + .6 * np.sin(A * RAD * folds + 2.2 * noise(P, 4.0, seed + 2))
        return fold * q * smooth(U, .2, 1.8) * (1.15 - .6 * smooth(U, 6, s.top))
    s = s.push(fn)
    P = [s.part(m)]
    a = np.arange(72) * 5.0
    if roll:
        c = s.at(a, .35 + .1 * noise(np.stack([a / 40, 0 * a], 1), 1, seed), roll * .35)
        P += [rope(np.concatenate([c, c[:1]]), roll, 3, 9, 6, m)]
    if flap:
        P.append(drape(lambda q: s.at(q, .1, .1), flap, 105, 255, .13, m, fit=fit, folds=9, fold=.5, flare=.15))
    if tie:
        n = s.normal(tz, .5)
        P.append(knot(s.at(tz, .5, .35), n, size, tails, m, fit, seed))
    return P, dict(front=band[0] + .3, side=band[1] + .3, back=band[2] + .3), s


# ================================================================ China
@hat("qing_summer liangmao")
def qing_summer(fit, color="silk #e2dac2", trim="#a81c1a", button="#b8301e", feather_="squirrel", R=14.5, H=10.5, seed=0, fringe_=1.0, straw=False, tilt=3, cord=True):
    """Qing summer hat: cone of woven splints under silk (straw=True: bare), red fringe, button, feather tube. feather_: peacock, squirrel, None"""
    s = wide([(0, 0), (1.6, -.55), (R * .35, -H * .30), (R * .72, -H * .68), (R, -H)], 17.0, .32, tilt, bumps=.12, seed=seed)
    body_ = "basket kind=twill #cfb27a size=.8" if straw else mt(color, "silk")
    P = [s.part(body_, u0=-.05, uv="flat"), s.part("cotton #8a1c1c", u1=0, uv="flat"), headring(fit)]
    P.append(s.ringcord(.1, .28, "silk #1c2a5a" if not straw else "straw #a8874c", off=0))
    if fringe_:
        P += [comb(s, int(1500 * fringe_), s.top * .10, off=.55, color=trim, seed=seed, over=0, w=.055), comb(s, int(800 * fringe_), s.top * .02, off=.35, color=trim, seed=seed + 1, over=.0, w=.055)]
    P.append(on_top(s, button_top(button)))
    P += tail_feather(s, feather_, s.top * .93, seed)
    if cord:
        P.append(chin((86, 5.4), r=.16, mat="silk #20203a", fit=fit, tie=4))
    return P, dict(front=6.0, side=4.8, back=2.8)


def tail_feather(s, kind="peacock", u=9.0, seed=0, L=27, a=180):
    """feather hanging behind a Qing hat from a small jade tube"""
    if not kind:
        return []
    p = s.at(a, u, .5)
    b = unit(s.at(a, u - 5, .5) - p)
    q = unit(b * .95 + (0, 0, -.05))
    P = [tube([p - q * 1.0, p + q * 3.6], .42, 10, "jade")]
    f = peacock(L, 1, seed) if kind == "peacock" else None
    if f is not None:
        f = f.bend(lambda v: np.stack([v[:, 0] - .010 * np.maximum(v[:, 2] - 7, 0) ** 2, v[:, 1], v[:, 2]], 1))
        P.append(aim(f, p + q * 2.6, q, s.normal(a, u)))
    elif kind == "squirrel":                                     # grey-blue squirrel tail, or crow feathers
        X = path([p + q * 2.6, p + q * 8, p + q * 13 + (0, 0, -1.8), p + q * 16 + (0, 0, -6)], 24)
        P.append(boa(X, np.interp(np.linspace(0, 1, 24), (0, .25, .8, 1), (.3, .9, .9, .2)), 2.0, 2600, "#4a5260", False, 1.0, fall=.2, seed=seed, lay=(1.0, 0)))
    elif kind == "blue":
        P += [aim(feather(20, 3.0, .10, "#24466a", tip="#141c2a", seed=seed + i), p + q * 2.6, q + (0, (i - .5) * .12, 0), s.normal(a, u)) for i in (0, 1)]
    return P


also("qing_straw", "qing_summer", straw=True, R=13.5, H=8.5, fringe_=.45, feather_=None, button="#c8923a")


@hat("qing_winter nuanmao")
def qing_winter(fit, color="silk #1a1a22", trim="#a81c1a", brim="velvet #121014", fur_=None, button="#b8301e", feather_="peacock", height=11.5, up=6.4, lean=2.6, seed=0, cord=False):
    """Qing winter hat: silk crown under red fringe, broad upturned brim of velvet, or fur (fur_=colour), button and feather"""
    s = cap([(1.0, .15, 3), (.97, .2, 6.0, .4), (.72, .1, 9.4, .8), (.34, 0, height - .5, 1), (0, 0, height, 1)], color, fit, (6.6, 5.0, 2.8), .05, 4, seed, .6, tilt=3)
    b = "fur " + fur_ if fur_ else brim
    P = [s.part(mt(color, "silk"))]
    c = cuff(s, lambda a: up * (1 + .06 * np.cos(2 * a * RAD)), lean, .3, .55, b, rows=9, curve=.25)
    P += [c, tube(c.grid[-1][:-1], .34, 8, b, closed=True), s.ringcord(.1, .34, b, off=.35)]
    if fur_:
        P += [pelt(c.grid[:, :-1], 7500, 1.2, fur_, seed=seed), pelt(c.grid[::-1, :-1], 3500, 1.0, fur_, seed=seed + 1)]
    P += [comb(s, 1500, up * .5, off=.5, color=trim, seed=seed, over=0, w=.055), on_top(s, button_top(button))]
    P += tail_feather(s, feather_, s.top * .86, seed)
    if cord:
        P.append(chin((86, 5.4), r=.16, mat="silk #20203a", fit=fit, tie=4))
    return P, dict(front=6.8, side=5.2, back=3.2)


also("qing_winter_fur", "qing_winter", fur_="#3a271c", button="#3a6a9a")
also("qing_winter_red", "qing_winter", brim="wool #7a2a1c", trim="#7a2a1c", feather_=None, up=7.5, lean=3.4, height=12.5)


@hat("qing_helmet")
def qing_helmet(fit, color="lacquer #17161a rough=.3", trim=GILT, cloth="cloth pat=flowers,#c89a2c,#e8c46a,#f0e0b0 kind=silk gold=1 size=.6", edge="silk #17161c", plume_="#a3201c", feathers=True, height=14.0, seed=0, guard=True, crest=True):
    """Qing bannerman's helmet: tall lacquered bowl with gilt ridges and brow plate, tube with plume, padded silk guards with gilt studs. cloth: banner colour"""
    h = height
    s = cap([(1.0, .15, 2.8, .2), (.99, .3, 5.6, .5), (.84, .25, 8.8, .8), (.56, .1, 11.4, 1), (.27, 0, 13.0, 1), (.14, 0, h, 1), (0, 0, h + .1, 1)], color, fit, (6.0, 4.8, 3.0), 0, room=.9, tilt=2, per=5)
    P = two(s, color) + [rib(s, a, .1, s.top - .4, 1.5, .26, trim, .8) for a in (0, 180)] + [rib(s, a, 2.4, s.top - .8, .9, .18, trim, .5) for a in (90, 270)] + [s.ringcord(.05, .2, trim, off=.03)]
    a = np.linspace(-64, 64, 40)                                 # brow plate with a cloud edge
    hi = lambda q: 3.0 + 1.1 * np.abs(np.cos(q * RAD * 4.2)) + 1.4 * np.exp(-(q / 11) ** 2)
    P.append(s.belt(.1, hi, .22, "inlay #a8803c gold=#e8c878 size=.6 rough=.4", -66, 66, 44, sink=.03))
    P.append(gem(.6, "#8a1420", trim).xf(s.frame(0, 2.6, .28)))
    P += peak_(s, 2.6, 4, color, fit, a=46, t=.22)
    t = s.P[-1, 0]
    P.append(on_top(s, lathe([(2.6, -.6), (2.5, -.2), (1.4, .2), (.8, .6), (.62, 1.4), (1.5, 2.2), (1.7, 2.7), (.9, 3.0), (.5, 3.4), (.42, 11.0), (.7, 11.3), (.5, 12.0), (.28, 13.0), (0, 14.6)], 22, trim)))
    if plume_:
        P += [tuft(t + s.axis * 9.8, s.axis, 7.5, plume_, 420, .5, .25, seed=seed), tuft(t + s.axis * 6.2, s.axis, 7.0, plume_, 380, .55, .2, seed=seed + 1)]
    if feathers:                                                 # eagle feathers or sable strips round the tube
        for i in range(6):
            b = i * 60 * RAD
            P.append(aim(feather(11, 1.9, .10, "#2a201a", tip="#17120f", seed=i), t + s.axis * 3.0 + (.5 * math.cos(b), .5 * math.sin(b), 0), s.axis + (.22 * math.cos(b), .22 * math.sin(b), 0), (math.cos(b), math.sin(b), 0)))
    if guard:
        e = lambda a: s.at(a, .1, .12)
        kw = dict(fit=fit, folds=0, fold=0, hug=.5, gap=.9)
        for a0, a1, L, k in ((62, 112, lambda q: 11.5 * np.sqrt(np.clip(1 - ((np.abs((q + 180) % 360 - 180) - 87) / 27.0) ** 2, .05, 1)) ** .5, 3), (-112, -62, lambda q: 11.5 * np.sqrt(np.clip(1 - ((np.abs((q + 180) % 360 - 180) - 87) / 27.0) ** 2, .05, 1)) ** .5, 3), (116, 244, lambda q: 13.0 + 0 * q, 9)):
            D = drop(e, L, a0, a1, rows=14, n=max(18, k * 5), flare=.10, seed=seed, **kw)
            P += [slab(D[::-1], .45, cloth), tube(path(np.concatenate([D[:, 0], D[-1, 1:-1], D[::-1, -1]]), 70), .26, 7, edge), studs_on(D, 4, k + 1, .34, trim, .28, edge=.14)]
    return P, dict(front=6.2, side=0, back=-5)


also("qing_helmet_white", "qing_helmet", cloth="cloth pat=flowers,#d8d2c2,#b8a878,#c8b88a kind=silk size=.6", edge="silk #8a1c1c")
also("qing_helmet_blue", "qing_helmet", cloth="cloth pat=flowers,#1f2f5a,#c8a050,#e0c88a kind=silk gold=1 size=.6", edge="silk #17161c")


@hat("douli")
def douli(fit, color="#c4a363", trim=None, R=20.0, H=11.5, seed=0, kind="leaf", rings=0, cord=True, top=17.5, knob=False, curve=.0, tilt=3, rim=.32):
    """conical hat of bamboo and leaves (China). kind: leaf twill open braid coil; rings: hoops of cane showing"""
    s = wide([(0, 0), (R * .16, -H * (.16 + curve)), (R * .5, -H * (.52 + curve)), (R, -H)], top, .3, tilt, bumps=.35, seed=seed)
    m = "basket kind=%s %s" % (kind, color) if color[0] == "#" else color
    uv = "polar" if kind in ("leaf", "braid", "coil") else "flat"
    P = [s.part(m, u0=-.05, uv=uv), s.part("basket kind=open %s size=1.4" % hexa(color, "#c4a363"), u1=0, uv="flat"), headring(fit), s.ringcord(.05, rim, "bamboo #a88a50", off=0, twist=True)]
    P += [s.ringcord(s.top * q, .10, "bamboo #8a6e3c", off=.03) for q in np.linspace(0, 1, rings + 2)[1:-1]]
    if knob:
        P.append(on_top(s, finial("button", 2, .6, "straw #a8874c")))
    if cord:
        P.append(chin((86, 5.0), r=.14, mat=mt(trim or "#20242c", "cotton"), fit=fit, tie=5))
    return P, dict(front=6.0, side=4.8, back=2.8)


also("douli_wide", "douli", R=25, H=10, kind="twill", top=16.5)


@hat("boxer")
def boxer(fit, color="cloth #a3201c kind=cotton pleat=1", trim=None, seed=0, sash=True):
    """red head cloth of the Boxers: wound turns over a kerchief, knot in front, ends hanging at the side"""
    P, c, s = kerchief(fit, color, (6.2, 4.4, .8), None, seed, roll=0, fold=.14)
    W = Wind(Wind.over(fit, (1.0, 1.0, 1.0, 1.6)), mat=color)
    for q in coils(3, 9, 19, 5, 12, 5, w=4.2, rng=RNG(seed + 2)):
        W.lap(q["way"], q["w"], .5, 3, .3, seed=int(q["way"][0] * 3) + seed)
    P += W.done()
    if sash:
        p, d = W.spot(52, 12, .1)
        P.append(knot(p, d, 1.7, ((.5, 19, 5), (-.6, 14, 4.5)), color, fit, seed))
    return P, c


@hat("towel yangbu")
def towel(fit, color="cloth #e4dfd2 kind=cotton", trim=None, seed=0):
    """white towel of the northern Chinese peasants and militiamen, knotted over the forehead"""
    P, c, s = kerchief(fit, color, (6.8, 5.0, 1.0), "front", seed, fold=.2, roll=.75, size=1.2, tails=((1.2, 3.2, 2.6), (-1.1, 3.0, 2.6)))
    return P, c


@hat("skullcap guapi")
def skullcap(fit, color="silk #17161c", trim="#a3201c", seed=0):
    """Chinese cap of six gores with a knot on top"""
    s = cap([(1.0, .1, 3), (.95, .1, 5.6, .4), (.68, .05, 8.4, .8), (.3, 0, 9.8, 1), (0, 0, 10.1, 1)], mt(color, "silk"), fit, (7.0, 5.6, 3.2), .06, 4, seed, .45)
    s = s.push(lambda P, A, U: .2 * (np.abs(np.cos(A * RAD * 3)) ** .4 - .8) * smooth(U, 1.8, 4))
    return [s.part(mt(color, "silk")), s.belt(.05, 1.7, .10, mt(color, "satin"), sink=.02), on_top(s, ball(.7, "silk " + trim, 14).move(0, 0, .55))], dict(front=7.4, side=6.0, back=3.6)


@hat("field_cap nationalist")
def field_cap(fit, color="cotton #7c7a5a", trim="leather #1a1512", height=9.6, badge="kmt", buttons=2, peak=4.6, flap=4.6, flare=.98, slope=1.4, crumple=.3, seed=0, band=(6.2, 4.8, 2.4), neck=None, strap_=False, cloth_peak=True, star="#b02018", sag=.6):
    """soft field cap with a folded flap and a short peak (Nationalist and Eighth Route Army, Japan). badge: kmt star bar None; neck: length of a sun flap of cloth strips"""
    m, h, k = mt(color, "cotton"), height, flare
    s = cap([(1.0, .05, h * .4, .1), ((1 + k) / 2, .10, h * .8, .3), (k, .1, h * .98, .4), (k * .93, 0, h * 1.04, .5), (k * .5, 0, h * 1.02 - sag, .7), (0, 0, h - sag, 1)], m, fit, band, crumple, 3.0, seed, .5, tilt=1, relax=9)
    a = np.arange(s.P.shape[1]) * 2 * np.pi / s.P.shape[1]
    s.P = s.P + s.axis * (slope * np.cos(a)[None] * smooth(s.u, 2, h)[:, None])[..., None]                   # higher in front
    s.measure()
    P = [s.part(m), s.ringcord(h * 1.0, .10, m)]
    if flap:
        P.append(s.belt(.1, lambda q: flap * (1 - .42 * np.exp(-(((q + 180) % 360 - 180) / 12) ** 2)), .17, m, sink=.03, bulge=.05))
        for i in range(buttons):
            P.append(lathe([(.42, 0), (.40, .12), (.2, .16), (0, .1)], 12, "horn #2a2420").rot("y", 90).xf(s.frame((i - (buttons - 1) / 2) * 7.5, 1.9, .22)))
    P += peak_(s, peak, 24, m if cloth_peak else trim, fit, a=54, t=.32)
    if strap_:
        P += [strap(s.path([(-62, .7), (-30, .9), (0, 1.0), (30, .9), (62, .7)], 26, .3), .9, .15, trim)] + [ball(.4, "brass", 10, (.5, 1, 1)).xf(s.frame(q, .7, .4)) for q in (-63, 63)]
    if badge == "kmt":                                           # white sun on blue
        P.append((lathe([(1.25, 0), (1.22, .12), (0, .14)], 26, "paint #1f3f8a gloss=.5").rot("y", 90) + plate_badge("sun", 1.0, "paint #ece8de gloss=.4").move(.12, 0, 0)).xf(s.frame(0, h * .66, .12)))
    elif badge:
        P.append(plate_badge(badge, 1.35, mt(star, "cotton") if badge == "star" else "brass").xf(s.frame(0, h * .66, .12)))
    if neck:
        for i in range(4):                                       # four overlapping strips
            c = 180 + (i - 1.5) * 40
            P.append(drape(lambda q: s.at(q, .5, .16 + .07 * (i % 2)), neck, c - 23, c + 23, .11, m, fit=fit, folds=7, fold=.35, flare=.16, hug=.12, gap=1.4, seed=i, n=14))
    return P, dict(front=6.6, side=5.2, back=2.8)


also("eighth_route", "field_cap", color="cotton #6f7074", badge="kmt")
also("viet_minh_cap", "field_cap", color="cotton #5a6244", badge="star", star="gold #d8a83a rough=.4", buttons=0, flap=0)


@hat("mao_cap liberation_cap")
def mao_cap(fit, color="cotton #5c6b46", trim=None, badge="star", star="#b01f18", height=8.6, seed=0, peak=5.2, octagon=False, band=(6.6, 5.2, 2.8)):
    """soft round cap with a stiff cloth peak and red star; octagon=True: the Red Army's eight-cornered cap"""
    m, h = mt(color, "cotton"), height
    s = cap([(1.0, .05, 3.0, .1), (1.02, .15, 3.6, .1), (1.12, .3, h * .86, .4), (1.08, .1, h * .99, .5), (1.0, 0, h * 1.02, .6), (.5, 0, h * 1.02, .8), (0, 0, h * 1.0, 1)], m, fit, band, .22, 3.2, seed, .5, tilt=1)
    if octagon:
        s = s.push(lambda P, A, U: .8 * (np.abs(np.cos(((A + 22.5) % 45 - 22.5) * RAD)) ** -1 - 1.04) * 9 * smooth(U, 4, h))
    P = [s.part(m), s.belt(.05, 3.0, .13, m, sink=.03), s.cord([(a, s.u[int(np.argmax(s.P[:, 0, 0]))]) for a in range(0, 360, 12)], .09, m, closed=True, off=.02)]
    P += peak_(s, peak, 20, m, fit, a=57, t=.36)
    if badge:
        P.append(plate_badge(badge, 1.5, mt(star, "cotton")).xf(s.frame(0, h * .55, .4)))
    return P, dict(front=7.0, side=5.6, back=3.2)


also("red_army_cap", "mao_cap", octagon=True, color="cotton #7a8290", height=9.0)
also("new_army_cap", "pahlavi", color="wool #1f2430", trim="leather #14100e", height=8.6, flare=1.08, badge="disc", braid_="#a3281e", band=(6.6, 5.2, 3.0), peak=5.0, drop_=30)


@hat("tiger_hood")
def tiger_hood(fit, color="cloth pat=tiger,#d09a34,#1c1512 kind=cotton size=.9", trim="#e8dcc0", seed=0):
    """hood of the 'tiger men' of the Qing army: yellow with black stripes, ears, eyes and teeth over the brow"""
    P = [cowl((60, .5, 4.6, 8.0), -12, .8, None, 9, .12, .3, color, fit, solid=True, hug=.4, seed=seed)]
    s = cap([(1.0, .4, 3), (.95, .5, 6, .3), (.7, .4, 9.2, .7), (.3, .2, 10.8, 1), (0, 0, 11.2, 1)], color, fit, (6.0, 4.6, 2.0), 0, room=.75)
    for sg in (1, -1):
        e = np.array([(-1.9, 0, 0), (-1.8, 0, 1.9), (0, 0, 3.4), (1.8, 0, 1.9), (1.9, 0, 0)])
        o = path(e, 24)
        ear = slab(np.stack([o * (1, 1, 0) + (0, 0, 0), o * (.8, 1, .55) + (0, -.5, 0), o]) + (0, 0, -.3), .35, color)
        P += [ear.rot("z", 90).xf(aim_m(s.at(sg * 62, 8.2, -.1), (.75, sg * .55, .1))), slab(np.stack([o * (.55, 1, 0), o * (.5, 1, .4) + (0, -.45, 0), o * (.62, 1, .72)]) + (0, .22, 0), .1, "cotton " + trim).rot("z", 90).xf(aim_m(s.at(sg * 62, 8.2, .12), (.75, sg * .55, .1)))]
        eye_ = lathe([(1.15, 0), (1.05, .28), (.6, .5), (0, .58)], 18, "cotton #ece4cc").rot("y", 90) + lathe([(.5, .5), (.45, .62), (0, .66)], 14, "lacquer #14110f").rot("y", 90)
        P += [eye_.xf(s.frame(sg * 25, 4.6, .15)), s.cord([(sg * 12, 6.2), (sg * 24, 6.9), (sg * 40, 5.4)], .28, "cotton #14110f", off=.15)]
    P += [s.cord([(-9, 7.6), (9, 7.6)], .2, "cotton #14110f", off=.15), s.cord([(-7, 8.7), (7, 8.7)], .2, "cotton #14110f", off=.15), s.cord([(-8, 6.4), (8, 6.4)], .2, "cotton #14110f", off=.15), s.cord([(0, 6.4), (0, 8.7)], .2, "cotton #14110f", off=.15)]
    P += [ball(.75, "cotton #7a1c1c", 12, (.6, 1.2, .8)).xf(s.frame(0, 3.3, .1))]
    return P, dict(front=7, side=-9, back=-9)


# ================================================================ Japan
def horn_plate(L=17, spread=7.0, w=2.4, mat_=GILT, t=.18):
    """one gilt horn of a kuwagata crest (left side), standing on the origin, seen from +x"""
    c = path([(0, .7, 0), (0, 2.4, L * .16), (0, spread * .66, L * .46), (0, spread * .93, L * .76), (0, spread * 1.05, L)], 18)[:, 1:]
    T = unit(np.gradient(c, axis=0))
    N = np.stack([T[:, 1], -T[:, 0]], 1)
    ww = w * np.interp(np.linspace(0, 1, 18), (0, .15, .5, .85, 1), (.42, .55, .62, .95, 1.05)) / 2
    a, b = c + N * ww[:, None], c - N * ww[:, None]
    end = c[-1] - T[-1] * L * .10
    return plate(np.concatenate([a, a[-1:] + T[-1:] * 1.1, [end], b[-1:] + T[-1:] * .5, b[::-1]]), t, mat_, bevel=.05, plane="yz")


def crest(kind="kuwagata", size=1.0, mat_=GILT, seed=0):
    """front crest of a Japanese helmet (maedate), standing on the origin and looking to +x: kuwagata crescent sun horns antlers fan spear"""
    if kind == "kuwagata":
        h = horn_plate(16.5 * size, 7.2 * size, 2.5 * size, mat_)
        base = plate(path([(0, -3.6, .3), (0, -2.2, 2.6), (0, 0, 3.2), (0, 2.2, 2.6), (0, 3.6, .3), (0, 1.6, -.2), (0, 0, .25), (0, -1.6, -.2)], 36, True)[:, 1:] * size, .22, mat_, bevel=.05, plane="yz")
        return join([h, h.mirror("y"), base, mon("dots", 1.0 * size, mat_).move(.12, 0, 1.6 * size)])
    if kind == "crescent":
        t = np.linspace(-118, 118, 40) * RAD
        r = 9.5 * size
        o = np.stack([np.sin(t), -np.cos(t)], 1) * r
        i = np.stack([np.sin(t * .985), -np.cos(t * .985)], 1) * r * .90 + (0, r * .15)
        return plate(np.concatenate([o, i[::-1]]) + (0, r + .2), .2, mat_, bevel=.05, plane="yz")
    if kind == "sun":
        r = 4.6 * size
        return (lathe([(r, -.12), (r, .08), (r * .93, .16), (0, .20)], 40, mat_).rot("y", 90)).move(0, 0, r + 1.0) + box(.25, 1.0, 1.6, mat_).move(-.05, 0, .6)
    if kind == "horns":                                          # water buffalo horns at the sides
        P = [path([(0, 1.0, 0), (.2, 5.0, 1.2), (.4, 8.5, 5.0), (.2, 9.5, 10), (-.2, 8.6, 14.5)], 18) * size]
        h = sweep(P[0], ring(14, 1), mat_, scale=np.stack([np.linspace(1.5, .22, 18), np.linspace(.7, .12, 18)], 1) * size, up=(1, 0, 0))
        return h + h.mirror("y")
    if kind == "antlers":
        out = []
        rng = RNG(seed + 4)
        main = path([(0, 1.0, 0), (-.8, 4.8, 2.6), (-1.0, 8.4, 7.4), (.2, 9.6, 13.0), (1.6, 8.0, 18.0)], 24) * size
        out.append(tube(main, np.linspace(.75, .22, 24) * size, 9, "bone #a58a5e"))
        for k, d, L in ((5, (.9, .15, .35), 4.6), (11, (.8, .3, .6), 5.2), (17, (.5, .5, .75), 4.2)):
            q = path([main[k], main[k] + unit(d) * L * .55 * size, main[k] + unit(np.array(d) + (0, 0, .5)) * L * size], 9)
            out.append(tube(q, np.linspace(.45, .1, 9) * size, 8, "bone #a58a5e"))
        h = join(out)
        h.v += h.normals() * (.05 * noise(h.v * (1, 1, .3), .5, 2))[:, None]
        return h + h.mirror("y")
    if kind == "fan":
        return fan(9.5 * size, 1.4, 105, 11, .35, .1, mat_).move(0, 0, .2)
    return finial("spike", 9 * size, .5, mat_)


@hat("kabuto")
def kabuto(fit, color="lacquer #141418 rough=.22", trim=GILT, lace="#8f1b1b", crest_="kuwagata", style="suji", plates=32, lame=5, seed=0, cord="#c9b98c", mask=False, wide_=1.0, size=1.0, lace2="#e6dcc0", inner="lacquer #6a1512", neck=11.5):
    """Japanese helmet. style: suji (ridged plates), hoshi (rows of rivets), zunari (plain, brow plate), momonari (peach, pointed), eboshi (tall court cap); crest_: see crest(); lace, lace2: silk of the neck guard;
    lame: number of its plates, wide_: how far it spreads; mask=True: iron half mask with moustache"""
    c = color
    r = [(1.02, .3, 2.4, .2), (1.0, .7, 5.2, .5), (.86, .7, 8.4, .8), (.54, .3, 10.9, 1), (.22, 0, 12.0, 1), (0, 0, 12.1, 1)]
    n = plates * 4 if style in ("suji",) else 88
    s = cap(r, c, fit, (5.8, 4.8, 3.2), 0, room=1.0, tilt=2, per=5, n=n)
    if style == "suji":
        s = s.push(lambda P, A, U: .26 * np.exp(-((((A + 180 / plates) % (360 / plates)) - 180 / plates) / (1.15 * 32 / plates)) ** 2) * smooth(U, 1.2, 2.2) * (1 - smooth(U, s.top - 2.0, s.top - 1.0)))
    if style in ("momonari", "eboshi"):
        L = (s.P - s.o) @ s.T
        q = smooth(L[..., 2], 3.0, 12.0) * (np.arange(len(s.P)) >= s.k)[:, None]
        tall = 5.5 if style == "momonari" else 17.0
        L[..., 1] *= 1 - (.45 if style == "momonari" else .30) * q
        L[..., 2] += tall * q ** 1.6
        L[..., 0] = L[..., 0] * (1 - (.35 if style == "momonari" else -.05) * q) - (0 if style == "momonari" else 3.0) * q
        if style == "eboshi":                                    # the top is a long flat fold leaning back
            L[..., 0] -= 2.5 * smooth(L[..., 2], 12, 28)
        s.P = L @ s.T.T + s.o
        s.measure()
    P = two(s, c, inner)
    if style == "suji":
        P += [s.cord([(a, u) for u in np.linspace(1.6, s.top - 1.4, 9)], .07, trim, off=.24, n=12) for a in np.arange(plates) * 360 / plates]
    if style == "hoshi":
        P.append(studs(s, [(a + (i % 2) * 7.5, u) for i, u in enumerate(np.linspace(2.2, s.top - 2.4, 8)) for a in np.arange(0, 360, 15)], .24, c, .02, 1.0))
        P += [rib(s, a, 1.4, s.top - 1.6, .5, .12, trim) for a in range(0, 360, 30)]
    if style == "zunari":
        P += [rib(s, 0, 2.0, s.top + 0, 5.5, .22, c, 4.2), rib(s, 180, 1.0, s.top, 5.5, .22, c, 4.2), s.belt(.2, 3.4, .2, c, -72, 72, sink=.03)]
        P.append(studs(s, [(sg * 15, u) for u in (3.8, 6, 8.2) for sg in (1, -1)] + [(a, 2.6) for a in (-60, -40, 40, 60)], .22, trim, .2))
    if style == "momonari":
        P.append(rib(s, 0, 1.8, s.top - .2, .9, .25, trim, .5))
        P.append(rib(s, 180, 1.0, s.top - .2, .9, .25, trim, .5))
    if style not in ("eboshi", "momonari"):
        P.append(on_top(s, lathe([(2.1, -.35), (2.2, -.1), (1.8, .18), (1.5, .16), (1.45, .42), (1.15, .5), (1.1, .8), (.75, .86), (.55, .6), (.3, .3), (0, .3)], 26, trim)))
    P += [s.belt(-.05, 1.3, .16, c, sink=.03), s.ringcord(1.35, .10, trim, off=.05)]
    P += peak_(s, 5.0, 26, c, fit, a=58, t=.26, u=.7) + [tube(s.at(np.linspace(-56, 56, 30), 1.4, .2), .13, 6, trim), studs(s, [(-30, 1.1), (0, 1.1), (30, 1.1)], .42, trim, .15, .9)]
    # neck guard: laced lames spreading like a bell, front ends turned back
    D = drop(lambda a: s.at(a, .35, .25), neck, 58, 302, rows=lame * 4 + 1, fit=fit, folds=0, fold=0, hug=0.0, flare=.62 * wide_, gap=1.2, n=54)
    ln = "cloth pat=lace,%s,%s kind=silk" % (lace, lace2)
    P += lames(D, lame, .16, c, trim, .30, ln, .26, .07)
    for sg in (1, -1):
        e = D[1:5, 0 if sg > 0 else -1]
        f = path([(0, 0, 0), (1.5, .7, 0), (2.3, 2.4, 0), (1.4, 4.4, 0), (-.6, 5.6, 0)], 12)[:, :2] * (1, sg)
        ang = math.atan2(e[0, 1], e[0, 0] - Skull.X) - sg * 40 * RAD
        k_, s_ = math.cos(ang), math.sin(ang)
        f = f @ np.array([[k_, s_], [-s_, k_]]) if sg > 0 else f @ np.array([[k_, s_], [-s_, k_]])
        z = np.linspace(-.1, -4.4, 6)
        G = np.stack([np.stack([e[0, 0] + f[:, 0] * (1 + .04 * i), e[0, 1] + f[:, 1] * (1 + .04 * i), 0 * f[:, 0] + e[0, 2] + q * (1 - .10 * np.linspace(0, 1, 12))], 1) for i, q in enumerate(z)])
        P += [slab(G[::-1], .2, "cloth pat=batik,#d8c494,#6a2a1c,#2a4a5a size=.7", sg < 0), tube(path(np.concatenate([G[0], G[1:, -1], G[-1, ::-1][1:], G[::-1, 0][1:-1]]), 44, True), .12, 6, trim, closed=True)]
        m = G[2, 7]
        nn = unit(np.cross(G[2, 8] - G[2, 6], (0, 0, 1.0))) * sg
        P.append(mon("dots", 1.05, trim).xf(aim_m(m + nn * .15, nn)))
    if crest_:
        p = s.at(0, 2.0, .35)
        big = crest(crest_, size, trim if crest_ != "antlers" else trim, seed).rot("y", 8)
        P += [box(.5, 1.5, 2.4, trim, .1).move(p + (.05, 0, .2)), big.move(p + (.3, 0, .8))]
    P.append(chin((78, 3.2), r=.30, mat="silk " + cord, fit=fit, tie=6, off=.35, twist=True))
    if mask:
        P += menpo(fit, c, seed, trim, ln)
    return P, dict(front=6.0, side=4.6, back=-2)


def menpo(fit=(1, 1), mat_="lacquer #3a1512", seed=0, trim=GILT, lace=None, hair="#d8d0c0", throat=True):
    """iron half mask that follows the face, with moustache and laced throat guard"""
    sk = skull(fit)
    x = np.linspace(-74, 74, 61)
    lo = lambda a: -9.6 + 3.4 * (np.abs(a) / 74) ** 2.2
    hi = lambda a: -.3 - 1.0 * np.exp(-(a / 9) ** 2) * 0 - .9 * np.exp(-((np.abs(a) - 26) / 16.0) ** 2) + 1.2 * smooth(np.abs(a), 45, 74)
    P = []
    for q in np.linspace(0, 1, 34):
        z = lo(x) + (hi(x) - lo(x)) * q
        P.append(sk.ring(x * RAD, z, .55 + .12 * np.sin((z * 2.2 + np.abs(x) * .12)) * smooth(np.abs(x), 14, 30)))
    P = np.array(P)
    out = [slab(P, .24, mat_), tube(path(np.concatenate([P[0], P[1:-1, -1], P[-1, ::-1], P[1:-1, 0][::-1]]), 150, True), .13, 6, mat_, closed=True)]
    rng = RNG(seed)
    n = 260
    a = rng.uniform(3, 24, n) * np.where(rng.random(n) < .5, -1, 1)
    p = sk.ring(a * RAD, -3.55 - .02 * np.abs(a) + rng.normal(0, .12, n), .72)
    out.append(strands(p, np.stack([.45 + 0 * a, np.sign(a) * .9, -.35 + 0 * a], 1), rng.uniform(1.8, 3.4, n), unit(p - (0, 0, -3.5)), .05, 5, .5, .02, "fur " + hair, seed))
    if throat:
        D = drop(lambda b: sk.ring(b * RAD, lo(b) + .3, .9), 6.5, -56, 56, rows=13, fit=fit, folds=0, fold=0, hug=.4, flare=.25, gap=1.3, n=30)
        out += lames(D, 3, .16, mat_, trim, .3, lace or "cloth pat=lace kind=silk", .2, .06)
    return out


also("kabuto_zunari", "kabuto", style="zunari", crest_="crescent", lace="#1f2f5a", color="lacquer #17181c rough=.3")
also("kabuto_hoshi", "kabuto", style="hoshi", crest_="kuwagata", lace="#2a5a3a", lame=4, wide_=1.25)
also("kabuto_momonari", "kabuto", style="momonari", crest_="sun", lace="#20202a", lace2="#8f1b1b", color="lacquer #7a1a14 rough=.25")
also("kabuto_eboshi", "kabuto", style="eboshi", crest_=None, color="silver #c8c4b8 rough=.35", lace="#20202a")
also("kabuto_antlers", "kabuto", style="suji", crest_="antlers", lace="#17171c", mask=True)
also("kabuto_horns", "kabuto", style="zunari", crest_="horns", lace="#8a5a1c", mask=True)


@hat("jingasa")
def jingasa(fit, color="lacquer #141418 rough=.2", trim=GILT, style="cone", crest_="three", R=18.5, H=9.0, flap=None, seed=0, cord="#e4dcc8", inner="lacquer #7a1712", tilt=3):
    """lacquered war hat. style: cone (foot soldiers), flat (samurai, ichimonji), point (toppai). flap: colour of a cloth hanging behind"""
    prof = dict(cone=[(0, 0), (R * .20, -H * .10), (R * .52, -H * .42), (R * .82, -H * .82), (R, -H)], flat=[(0, 0), (R * .3, -H * .10), (R * .62, -H * .45), (R * .85, -H * .85), (R, -H)], point=[(0, 0), (R * .12, -H * .22), (R * .45, -H * .62), (R, -H)])[style]
    top = dict(cone=15.6, flat=14.6, point=19.0)[style]
    s = wide(prof, top, .28, tilt, seed=seed)
    P = [s.part(color, u0=-.05), s.part(inner, u1=0), headring(fit, mat_="cotton #2a3a5a"), s.ringcord(.05, .20, color, off=0)]
    P.append(on_top(s, lathe([(1.1, -.12), (1.05, .1), (.5, .22), (.45, .5), (.25, .6), (0, .62)], 18, trim)))
    if crest_:
        P.append(mon(crest_, 2.1, trim).xf(s.frame(0, s.top * .42, .06)))
        P.append(mon(crest_, 2.1, trim).xf(s.frame(180, s.top * .42, .06)))
    if flap:
        P.append(drape(lambda a: s.at(a, .1, 0) * (.72, .72, 1) + np.stack([0 * a - .3, 0 * a, 0 * a + 1.6], 1), 15.5, 88, 272, .12, mt(flap, "cotton"), fit=fit, folds=9, fold=.6, flare=.06, hug=.35, gap=1.2, seed=seed))
    P.append(chin((86, 5.0), r=.24, mat="cotton " + cord, fit=fit, tie=6, twist=True))
    return P, dict(front=6.0, side=4.8, back=2.8)


also("jingasa_flat", "jingasa", style="flat", R=20, H=5.2, crest_="cross")
also("jingasa_point", "jingasa", style="point", R=18, H=12.5, crest_="dots", flap="#e6e0d2", color="lacquer #5a1512 rough=.3")
also("sandogasa", "douli", kind="coil", color="#c8aa6c", R=21, H=8.5, top=15.5, curve=-.10)
also("sugegasa", "douli", kind="leaf", color="#cdb57c", R=19, H=10, rings=3)


@hat("amigasa")
def amigasa(fit, color="#c2a467", trim=None, seed=0, deep=15.0, R=15.5):
    """deep basket hat of wandering samurai"""
    s = wide([(0, 0), (5.2, -.9), (9.8, -4.6), (13.2, -10.0), (R, -deep)], 15.8, .32, 4, bumps=.2, seed=seed)
    return [s.part("basket kind=twill %s size=1.3" % color, u0=-.05, uv="polar"), s.part("basket kind=twill %s" % color, u1=0, uv="polar"), s.ringcord(.05, .34, "straw #a8874c", off=0, twist=True), headring(fit)], dict(front=6, side=4.8, back=2.8)


@hat("hachimaki")
def hachimaki(fit, color="cotton #ece8de", trim="#b01c1c", sun=True, w=3.4, seed=0, tails=(17, 13)):
    """white head band with a red sun"""
    P, s = headband(fit, color, w, (7.4, 5.6, 3.2), tails=tails, tail_w=w * .95, seed=seed)
    if sun:
        P.append(sun_disc(s, w, trim))
    return P, None


@hat("hachigane")
def hachigane(fit, color="cotton #ece8de", trim="iron #55524e wear=.4", seed=0, w=4.0):
    """head band with a sewn-on iron plate (Shinsengumi)"""
    P, s = headband(fit, color, w, (6.9, 5.2, 3.0), tails=(20, 16), seed=seed)
    P += [s.belt(.5, w - .5, .16, trim, -46, 46, 34, sink=.02), studs(s, [(a, u) for a in (-43, -15, 15, 43) for u in (.85, w - .85)], .15, trim, .2)]
    return P, None


@hat("tenugui")
def tenugui(fit, color="cloth pat=wave,#1c2c58,#d8d8d2 kind=cotton size=1.7", trim=None, tie="back", seed=0):
    """printed cotton towel tied over the head"""
    P, c, s = kerchief(fit, color, (6.6, 4.8, .6), tie, seed, roll=.5, size=1.2, tails=((.7, 8, 4.5), (-.6, 6, 4.5)))
    return P, c


@hat("zukin ninja")
def zukin(fit, color="cloth #1c1b22 kind=cotton pleat=1", trim=None, seed=0, slit=(1.7, 1.9), knot_=True):
    """black hood of a night fighter: eyes free"""
    m = mt(color, "cotton")
    P = [cowl((66, 1.9, slit[0], slit[1]), -11.8, .55, .4, 13, .16, .22, m, fit, hug=.45, seed=seed, wave=.3)]
    W = Wind(Wind.over(fit, (.9, .9, .9, 1.4)), mat=m)
    for q in ([12, 10, 5, 4], [16, 8, 2, 12]):
        W.lap(q, 4.6, .32, 4, .24, seed=int(q[0]) + seed)
    P += W.done()
    P.append(veil((-1.1, 1.4, .5), (-8.6, -7.0, -6.0), (.85, 1.0), 4, .24, 1.4, .25, m, fit, seed=seed))
    if knot_:
        P.append(knot((-11.6 * fit[1], 0, 4.5), (-1, 0, .1), 1.4, ((.6, 13, 4), (-.5, 10, 4)), m, fit, seed))
    return P, dict(front=6, side=0, back=-9)


@hat("bokuzukin padded_hood")
def bokuzukin(fit, color="cloth pat=stripes,#3a4662:1.3,#8a8a86:.25,#3a4662:.7,#a8543a:.2 kind=cotton", trim="#d8d0bc", seed=0):
    """quilted hood of Japanese civilians in air raids"""
    P = [cowl((57, .6, 5.6, 9.4), -13.0, 1.5, .6, 9, .3, .7, color, fit, hug=.3, seed=seed, wave=.5, flare=.05), cowl((56, .7, 5.4, 9.2), -12.8, .9, .4, 0, 0, .3, "cotton " + trim, fit, hug=.3, solid=False)]
    P.append(chin((66, -2.5), r=.18, mat="cotton " + trim, fit=fit, tie=7, off=1.8, mid=[(56, -5.5), (40, -8.0), (26, -9.6)]))
    return P, dict(front=7, side=-9, back=-9)


def roof(rx, ry, z, top=16.0, t=.3, tilt=3.0, n=96, rows=16, x=-.9, k=2.0):
    """a hat like a bent sheet: oval outline rx, ry (cm; k: boxiness), height z(x, y) relative to top"""
    a = np.arange(n) * 2 * np.pi / n
    c, s_ = np.cos(a), np.sin(a)
    r = 1 / (np.abs(c) ** k + np.abs(s_) ** k) ** (1 / k)
    q = np.linspace(1, 0, rows)[:, None]
    X, Y = rx * r * c * q, ry * r * s_ * q
    U = np.stack([X, Y, z(X, Y)], -1)
    L = U - (0, 0, t)
    T = rot("y", -tilt)
    o = np.array([x, 0, top])
    s = Shell(np.concatenate([L[::-1], L[:1] * .5 + U[:1] * .5 + np.stack([c, s_, 0 * a], 1)[None] * t * .4, U]) @ T.T + o, rows)
    s.axis, s.o, s.T = T[:, 2], o - T[:, 2] * 8, T
    s.measure()
    return s


@hat("nirayama shogunate_hat")
def nirayama(fit, color="lacquer #17171b rough=.3", trim="#e4dccb", crest_=None, seed=0):
    """black folding hat of the shogun's drilled infantry (Nirayama-gasa), white edge band"""
    s = roof(17.5, 12.0, lambda x, y: -9.6 * (np.abs(y) / 12) ** 1.12 - 3.0 * (x / 17.5) ** 2 + .5 * (x / 17.5), 16.8, .3, 4, k=2.4)
    P = [s.part(color, u0=-.05), s.part("lacquer #6a1512", u1=0), headring(fit, mat_="cotton #2a3a5a")]
    P += [s.belt(.15, 1.3, .06, "paint %s gloss=.4" % trim, sink=.02), s.ringcord(.05, .18, color, off=0), s.cord([(0, 1), (0, s.top * .5), (0, s.top - .1)], .22, color, off=.05), s.cord([(180, 1), (180, s.top * .5), (180, s.top - .1)], .22, color, off=.05)]
    if crest_:
        P += [mon(crest_, 1.9, GILT).xf(s.frame(a, s.top * .5, .06)) for a in (90, 270)]
    P.append(chin((86, 5.0), r=.2, mat="cotton #e4dcc8", fit=fit, tie=5))
    return P, dict(front=6, side=4.8, back=2.8)


@hat("shaguma yak_wig")
def shaguma(fit, color="#9c2a1c", trim=None, L=24.0, n=2600, seed=0, front=7.5, band="#e8e2d4", helmet=True):
    """long-haired yak wig of the Boshin war officers: red (Tosa), white (Choshu), black (Satsuma)"""
    s = cap([(1.0, .4, 3), (.97, .8, 6.0, .3), (.76, .8, 9.6, .7), (.36, .3, 12.0, 1), (0, 0, 12.6, 1)], "fur " + mix_(color, "#100c0a", .45), fit, (5.0, 3.8, .8), .1, 3, seed, .7, tilt=2)
    rng = RNG(seed)
    a, u = s.spots(n, .1, 99, rng)
    p, N = s.at(a, u, -.05), s.normal(a, u)
    d = np.abs((a + 180) % 360 - 180)
    q = smooth(d, 38, 78)
    q2 = u / s.top
    ln = (front + (L - front) * q) * rng.uniform(.8, 1.08, n) * (1 + .25 * q2)
    D = N * (.22 + .5 * q2[:, None] ** 3) + lut(-s.U, *s._ij(a, u)) * 1.0 + rng.normal(0, .10, (n, 3))
    P = [s.part("fur " + mix_(color, "#100c0a", .5)), strands(p, D, ln, N, .075, 10, .97, .018, "fur " + color, seed, root=.5, tip=1.12, fit=fit, gap=1.0, freq=2.4)]
    if band:
        P.append(chin((84, 3.4), r=.22, mat="cotton " + band, fit=fit, tie=5, off=1.2))
    return P, dict(front=5, side=3, back=0)


also("shaguma_white", "shaguma", color="#e2dccd", band="#7a1a1a")
also("shaguma_black", "shaguma", color="#1c1816")
also("ija_field_cap", "field_cap", color="cotton #8a7f56", badge="star", star="gold #d8a83a rough=.4", buttons=0, flap=0, height=10.4, slope=.6, flare=.94, strap_=True, neck=13.5, peak=4.2, crumple=.22, band=(6.0, 4.6, 2.2))
also("ija_cap", "pahlavi", color="wool #8a7a4c", trim="leather #17120e", height=8.0, flare=1.09, badge="star", braid_="#a02a1e", band=(6.6, 5.2, 3.0), peak=4.8, drop_=32)
also("meiji_cap", "pahlavi", color="wool #17181f", trim="leather #14100e", height=8.2, flare=1.04, badge="star", braid_="#c8a03a", band=(6.6, 5.2, 3.0), peak=4.6, drop_=24)


# ================================================================ Korea
@hat("jeonrip beonggeoji")
def jeonrip(fit, color="felt #16151a", trim="#b0221c", R=17.0, seed=0, plate_=True, feathers=True, beads=True, red=True, crownh=9.5):
    """felt hat of the Korean soldiers: round crown, broad soft brim lined with red, tassel, peacock feather and a string of beads"""
    h = crownh
    s = cap([(1.02, .5, 1.6, .3), (1.0, .5, h * .55, .6), (.78, .3, h * .88, .9), (.4, 0, h * 1.04, 1), (0, 0, h * 1.08, 1)], color, fit, (6.4, 5.4, 3.6), .08, 4, seed, .6, tilt=1, lining=False)
    a = np.arange(s.P.shape[1]) * 2 * np.pi / s.P.shape[1]
    e = s.at(np.degrees(a), .25, .0)
    out_ = unit((e - s.o) - np.outer((e - s.o) @ s.axis, s.axis))
    q = np.linspace(0, 1, 9)[:, None, None]
    r0 = np.linalg.norm((e - s.o) - np.outer((e - s.o) @ s.axis, s.axis), axis=1)
    B = e + out_ * ((R - r0) * 1.0)[:, None] * q + s.axis * (-.6 * np.sin(q * np.pi) * .8 - 1.4 * q ** 2 * np.abs(np.cos(a))[:, None] ** 2 + 1.0 * q ** 2 + .25 * noise(np.stack([np.cos(a) * 3, np.sin(a) * 3], 1), 1.5, seed)[:, None] * q)
    B = np.concatenate([B, B[:, :1]], 1)
    P = [s.part(color), slab(B, .28, color, True), slab(B - s.axis * .24, .08, "silk #a3201c" if red else color, True), tube(B[-1][:-1], .2, 6, color, closed=True)]
    P += [s.belt(.2, 1.8, .14, "silk " + trim, sink=.03), rope(np.concatenate([s.at(np.arange(72) * 5.0, 2.0, .15), s.at(np.zeros(1), 2.0, .15)]), .2, 3, 60, mat="silk #d8a83a")]
    if plate_:
        P.append((lathe([(1.7, 0), (1.65, .12), (1.4, .2), (0, .22)], 26, "brass").rot("y", 90) + plate_badge("star", .9, "copper").move(.22, 0, 0)).xf(s.frame(0, 4.2, .1)))
    p = s.P[-1, 0]
    P.append(on_top(s, lathe([(1.0, -.1), (.95, .15), (.4, .3), (.45, .6), (.35, .9), (0, 1.0)], 16, GILT)))
    P.append(tuft(p + s.axis * .6, s.axis + s.at(90, 0) * 0, 14.5, trim if trim[0] == "#" else "#b0221c", 460, .55, .12, seed=seed, w=.05))
    if feathers:
        f = peacock(20, 1, seed, 4.0).bend(lambda v: np.stack([v[:, 0] - .016 * np.maximum(v[:, 2] - 3, 0) ** 2, v[:, 1], v[:, 2]], 1))
        P.append(aim(f, p + s.axis * .4, -s.at(180, 1) * 0 + (-.75, -.25, .35), (-.2, 0, 1)))
    if beads:
        for sg in (1, -1):
            c = hang(s.at(sg * 88, .2, .4), 21, (0, sg * .2, 0), 30, fit, .8)
            c = path(np.concatenate([c[:18], [c[18] * (1, .6, 1) + (3.5, 0, -.5), (10.5, sg * .8, -15.5)]]), 30)
            P.append(join([ball(.32 if i % 4 else .46, "coral #c8622a rough=.3" if i % 4 else "jade", 8).move(q_) for i, q_ in enumerate(c)]))
    return P, dict(front=6.7, side=5.7, back=3.9)


@hat("gat")
def gat(fit, color="basket kind=open #14120f size=.35 relief=.5", trim="#1a1714", R=17.0, H=11.5, seed=0):
    """fine black horsehair hat of the Korean gentry"""
    s = cap([(.92, .1, 1.0, .6), (.86, 0, H * .5, .9), (.80, 0, H * .97, 1), (.80, 0, H, 1), (.80, 0, H, 1), (.4, 0, H + .25, 1), (0, 0, H + .3, 1)], color, fit, (7.4, 6.4, 4.8), 0, room=.5, tilt=1, lining=False)
    n = s.P.shape[1]
    a = np.arange(n) * 2 * np.pi / n
    e = s.at(np.degrees(a), .3, 0)
    w = (e - s.o) - np.outer((e - s.o) @ s.axis, s.axis)
    r0 = np.linalg.norm(w, axis=1)
    q = np.linspace(0, 1, 10)[:, None, None]
    B = e + unit(w) * (R - r0)[:, None] * q + s.axis * (1.1 * q ** 2 - .4 * q)
    B = np.concatenate([B, B[:, :1]], 1)
    P = [s.part(color), slab(B, .12, color, True), tube(B[-1][:-1], .13, 6, "lacquer #14120f", closed=True), s.belt(.1, 1.5, .08, "silk #17151a", sink=.02)]
    hb, _ = headband(fit, "basket kind=twill #1a1612 size=.4", 4.0, (6.9, 5.4, 3.2), .1, None, crease=.0)
    P += hb + [chin((86, 6.2), w=1.2, r=.1, mat="silk #17151a", fit=fit, tie=9)]
    return P, dict(front=7.0, side=5.6, back=3.4)


@hat("korean_helmet tugu")
def korean_helmet(fit, color="lacquer #1a1719 rough=.28", trim=GILT, cloth="wool #8a1f1c", fur_="#2c2018", height=14.5, seed=0, plume_="#a81f1c"):
    """Korean conical helmet with brow plate, trident finial, red tassel and studded side flaps"""
    h = height
    s = cap([(1.0, .2, 2.8, .2), (.95, .3, 6.0, .5), (.74, .2, 9.4, .8), (.44, .05, 12.0, 1), (.18, 0, h - .3, 1), (0, 0, h, 1)], color, fit, (6.0, 4.8, 3.0), 0, room=.9, tilt=2, per=5)
    P = two(s, color) + [rib(s, a, .2, s.top - .4, 1.3, .2, trim, .6) for a in (0, 90, 180, 270)] + [s.belt(.05, 2.2, .14, trim, sink=.03), s.belt(.1, lambda q: 3.0 + 1.6 * np.exp(-(q / 16) ** 2), .24, trim, -60, 60, 40, sink=.03), mon("three", 1.0, "copper").xf(s.frame(0, 3.2, .3))]
    P += [mon("ring", 1.5, trim).xf(s.frame(a, 6.6, .1)) for a in (45, 135, 225, 315)]
    P += peak_(s, 3.4, 12, color, fit, a=50, t=.24)
    P.append(on_top(s, finial("lotus", 7.0, .55, trim)))
    p = s.P[-1, 0]
    P += [tube(path([p + s.axis * 5.5, p + s.axis * 6.6 + (0, sg * 1.3, 0), p + s.axis * 9.6 + (0, sg * 1.1, 0)], 10), np.linspace(.25, .08, 10), 7, trim) for sg in (1, -1)] + [tube([p + s.axis * 5, p + s.axis * 8, p + s.axis * 11.2], [.28, .25, .05], 8, trim)]
    P.append(tuft(p + s.axis * 3.6, s.axis, 11, plume_, 440, seed=seed))
    e = lambda a: s.at(a, .1, .12)
    for a0, a1, L, k in ((60, 114, 12.0, 4), (-114, -60, 12.0, 4), (118, 242, 12.5, 8)):
        c = (a0 + a1) / 2
        D = drop(e, lambda q: L * np.clip(1 - (np.abs(q - c) / ((a1 - a0) / 2 + 2)) ** 6 * .35, .1, 1), a0, a1, rows=13, n=max(18, k * 4), flare=.10, seed=seed, fit=fit, folds=0, fold=0, hug=.5, gap=.9)
        b = path(np.concatenate([D[:, 0], D[-1, 1:-1], D[::-1, -1]]), 70)
        P += [slab(D[::-1], .4, cloth), boa(b, .45, .8, 1500, fur_, False, up=unit((b - (Skull.X, 0, 0)) * (1, 1, .02)), fall=.1, seed=seed), studs_on(D, 4, k + 1, .32, trim, .25, edge=.15)]
    return P, dict(front=6.2, side=0, back=-5)


@hat("korean_topknot manggeon")
def manggeon(fit, color="cotton #17151a", trim=None, seed=0, knot_=True, tails=()):
    """head band of the Korean peasant soldiers with the tied topknot"""
    P, s = headband(fit, color, 4.2, (7.0, 5.4, 3.0), knot_=180 if tails else None, tails=tails or (8, 6), seed=seed)
    if knot_:
        k = lathe([(1.5, 0), (1.55, .8), (1.25, 1.6), (1.35, 2.6), (1.55, 3.8), (1.35, 5.0), (.7, 5.8), (0, 6.0)], 18, "hair #14110f")
        P.append(k.rot("y", 6).move(1.4, 0, 12.4) + rope(np.stack([np.cos(np.linspace(0, 6.28 * 3, 60)) * 1.42 + 1.55, np.sin(np.linspace(0, 6.28 * 3, 60)) * 1.42, np.linspace(13.6, 14.7, 60)], 1), .16, mat=mt(color, "cotton")))
    return P, None


also("korean_white_band", "korean_topknot", color="cotton #ebe6da", tails=(15, 12))


@hat("paeraengi")
def paeraengi(fit, color="#c8aa6a", trim="#ebe6da", seed=0):
    """bamboo hat of Korean commoners with two cotton balls"""
    s = wide([(0, 0), (4.6, -.5), (7.6, -3.6), (9.0, -7.0), (13.0, -8.6), (17.0, -9.8)], 15.4, .25, 3, bumps=.2, seed=seed)
    P = [s.part("basket kind=twill %s size=.8" % color, u0=-.05, uv="flat"), s.part("basket kind=twill %s" % color, u1=0, uv="flat"), s.ringcord(.05, .2, "bamboo #a88a50", off=0), headring(fit)]
    for sg in (1, -1):
        b = ball(1.7, "wool " + trim, 14)
        P.append(b.move(s.at(sg * 70, s.top * .60, 1.4)) + strands(s.at(sg * 70, s.top * .60, 1.4) + unit(RNG(3).normal(0, 1, (500, 3))) * 1.6, unit(RNG(3).normal(0, 1, (500, 3))), .7, None, .05, 2, .1, .1, "fur " + trim, 1))
    P.append(chin((86, 5.2), r=.14, mat="cotton #20242c", fit=fit, tie=6))
    return P, dict(front=6, side=4.8, back=2.8)


# ================================================================ Vietnam
@hat("non_la")
def non_la(fit, color="#d8c798", trim="#7a3a4a", R=20.5, H=16.5, rings=15, seed=0, top=20.5):
    """palm-leaf cone sewn on sixteen hoops"""
    s = wide([(0, 0), (R * .33, -H * .33), (R * .66, -H * .66), (R, -H)], top, .22, 4, bumps=.25, seed=seed)
    P = [s.part("basket kind=leaf %s size=.8" % color, u0=-.05, uv="polar"), s.part("basket kind=leaf %s size=.8" % color, u1=0, uv="polar"), s.ringcord(.05, .26, "bamboo #b59a5c", off=0)]
    P += [s.ringcord(s.top * q, .055, "bamboo #a88c50", off=.03) for q in np.linspace(0, 1, rings + 1)[1:-1]]
    P += [headring(fit, h=3.2, mat_="bamboo #b59a5c"), chin((86, 5.0), w=1.6, r=.08, mat="silk " + trim if trim[0] == "#" else trim, fit=fit)]
    return P, dict(front=6, side=4.8, back=2.8)


@hat("non_dau")
def non_dau(fit, color="#b48d4e", trim="#a81f1c", R=15.0, H=8.8, seed=0, finial_="brass", tuft_=True, lacquer=.6, wide_=False):
    """small bamboo war hat of the Vietnamese soldiers with metal point and red tuft"""
    s = wide([(0, 0), (R * .22, -H * .20), (R * .60, -H * .62), (R, -H)], 16.4, .3, 3, bumps=.1, seed=seed)
    m = "basket kind=coil %s lacquer=%s" % (color, lacquer) if color[0] == "#" else color
    P = [s.part(m, u0=-.05, uv="polar"), s.part("basket kind=twill #a88a50", u1=0, uv="flat"), headring(fit, mat_="cotton #7a1f1c"), s.ringcord(.05, .3, "bamboo #7a5a2c", off=0), s.ringcord(s.top * .5, .12, "bamboo #7a5a2c", off=.03)]
    P.append(on_top(s, lathe([(3.0, -.75), (2.9, -.5), (1.6, .15), (.8, .6), (.5, 1.2), (.7, 1.6), (.35, 2.2), (0, 3.6)], 24, finial_)))
    if tuft_:
        P.append(tuft(s.P[-1, 0] + s.axis * 1.1, s.axis, 9.0, trim if trim[0] == "#" else "#a81f1c", 380, .6, .12, seed=seed))
    P.append(chin((86, 5.2), w=1.0, r=.09, mat="cotton #9a1f1c", fit=fit, tie=6))
    return P, dict(front=6, side=4.8, back=2.8)


also("non_wide", "douli", color="#b99a5c", kind="coil", R=22, H=7.0, top=15.0, trim="#d8d0bc", rings=2)


@hat("salacco linh_tap")
def salacco(fit, color="lacquer #6a4a22 rough=.35", trim="#a81f1c", R=11.5, H=3.0, seed=0, turban_="#16161b", ribbons=True):
    """small flat hat of the French-led Tonkinese riflemen on a black turban, red ribbons"""
    P, c = turban(fit, "cloth %s kind=cotton pleat=1" % turban_, style="coil", w=3.8, t=.5, folds=2, bulk="small", laps=over_top(5, 9.0) + coils(5, 8, 24, 3, 13, 5, w=4.2), seed=seed)
    s = wide([(0, 0), (R * .30, -H * .18), (R * .75, -H * .62), (R, -H)], 16.6, .3, 4, seed=seed)
    P += [s.part(color, u0=-.05), s.part("basket kind=twill #a88a50", u1=0, uv="flat"), s.ringcord(.05, .22, "brass", off=0), on_top(s, lathe([(1.6, -.3), (1.5, 0), (.7, .3), (.4, .9), (0, 1.6)], 20, "brass"))]
    if ribbons:
        P.append(chin((84, 10.0), w=1.5, r=.08, mat="cotton " + trim, fit=fit, off=1.6, tie=9, mid=[(80, 3.0), (72, -3.5), (52, -7.5), (32, -9.6)]))
        P.append(knot((-12.2, 0, 6.5), (-1, 0, 0), 1.4, ((.5, 20, 3.4), (-.5, 17, 3.4)), "cotton " + trim, fit, seed))
    return P, c


@hat("khan man_turban")
def khan(fit, color="silk #17161f", trim=None, turns=7, seed=0, v=True):
    """neat ring turban of the Vietnamese: even narrow folds, the top of the head free"""
    W = Wind(Wind.over(fit, (.55, .6, .6, .6)), mat=gathered(color, "silk") if color[0] == "#" else color)
    for i in range(turns):
        q = i / (turns - 1)
        e = 9 + 19 * q
        g = (4.5 if i % 2 else -4.5) * (1 if v else 0) * (1 - q * .3)
        W.lap([(0, e + 3.5 - 1.0 * q), (40, e + g * .8), (90, e - 2 - g * .2), (180, e - 9), (270, e - 2 + g * .2), (320, e - g * .8)] if v else (e, e - 2, e - 9, e - 2), 3.1, .42, 2, .16, seed=seed + i, crease=.15, wander=.3)
    P = W.done()
    return P, dict(cover_of(P))


@hat("khan_ran")
def khan_ran(fit, color="cloth pat=scarf,#ece7db,#18181e kind=cotton", trim=None, seed=0, tie="side"):
    """checked scarf of the Mekong delta tied round the head"""
    P, c, s = kerchief(fit, color, (6.8, 5.0, 1.2), tie, seed, roll=.8, size=1.3, tails=((.8, 9, 5), (-.6, 7, 5)))
    return P, c


@hat("mu_coi pith")
def pith(fit, color="canvas #55603c", trim="leather #3a2818", badge="star", star="gold #d8a83a rough=.4", height=11.6, brim=4.2, back=6.0, seed=0, vent=True, puggaree=None, band=(6.0, 4.8, 2.6), neck=None, down=(28, 34), badge_disc="#a3201c", net=False):
    """sun helmet. brim, back: width of the brim in front and behind, puggaree: folded cloth round it, badge on a red disc; defaults: the Vietnamese mu coi"""
    m, h = mt(color, "canvas"), height
    s = cap([(1.03, .5, 1.6, .2), (1.02, .8, h * .42, .4), (.84, .7, h * .72, .7), (.45, .3, h * .94, 1), (0, 0, h * 1.0, 1)], m, fit, band, .03, 5, seed, .9, tilt=1, lining=True)
    n = s.P.shape[1]
    a = np.arange(n) * 2 * np.pi / n
    e = s.at(np.degrees(a), .15, 0)
    w = (e - s.o) - np.outer((e - s.o) @ s.axis, s.axis)
    B0 = np.where(np.cos(a) > 0, brim * .72 + brim * .28 * np.cos(a), brim * .72 + (back - brim * .72) * np.cos(a) ** 2)
    sl = np.tan(np.where(np.cos(a) > 0, down[0], down[1]) * RAD)
    q = np.linspace(0, 1, 7)[:, None]
    B = e + unit(w) * (B0 * q)[..., None] - s.axis * (sl * B0 * (q ** 1.15))[..., None]
    B = np.concatenate([B, B[:, :1]], 1)
    P = [s.part(m), slab(B, .42, m, True), tube(B[-1][:-1], .24, 7, m, closed=True), s.belt(.35, 2.4, .12, m if not puggaree else mt(puggaree, "cotton"), sink=.03)]
    P += [s.cord([(q_, 2.2), (q_, s.top * .55), (q_, s.top - .3)], .10, m, off=.02) for q_ in (0, 90, 180, 270)]
    if puggaree:
        P += [s.ringcord(.8 + i * .55, .34, gathered(puggaree), off=.18) for i in range(5)]
    if vent:
        P.append(on_top(s, lathe([(1.5, -.2), (1.5, .3), (1.2, .5), (.5, .62), (0, .65)], 20, m)))
    if badge:
        d = lathe([(1.5, 0), (1.46, .14), (0, .18)], 26, "paint %s gloss=.5" % badge_disc).rot("y", 90) if badge_disc else None
        P.append(join([d, plate_badge(badge, 1.15 if d else 1.7, mt(star, "cotton")).move(.16, 0, 0)]).xf(s.frame(0, h * .48, .2)))
    if net:
        P += [s.cord([(a0 + sg * k * 7, u) for k, u in enumerate(np.linspace(.6, s.top - .8, 8))], .05, "cotton #6a6a48", off=.1, n=24) for a0 in range(0, 360, 20) for sg in (1, -1)]
    if neck:
        P.append(drape(lambda q_: s.at(q_, .2, .4), neck, 100, 260, .12, m, fit=fit, folds=9, fold=.5, flare=.1, hug=.2, gap=1.4))
    P.append(strap(np.concatenate([s.at(np.linspace(-80, 80, 40), .9, .32)]), .8, .14, trim))
    return P, dict(front=6.4, side=5.2, back=3.0)



@hat("kabalak enveriye")
def kabalak(fit, color="#8d8058", trim="#7d7048", height=11.4, brim=2.4, back=3.4, seed=0, folds=4, neck=None, badge=None):
    """Ottoman cloth helmet of the First World War: khaki cloth wound crosswise over a frame of plaited straw; small sloping brim. neck: length of a cloth behind"""
    m = gathered(color) if color[0] == "#" else color
    P, c = pith(fit, m, m, None, height=height, brim=brim, back=back, vent=False, down=(40, 44), seed=seed, neck=neck)
    P.pop()                                                      # no leather strap
    h = height
    s = cap([(1.03, .5, 1.6, .2), (1.02, .8, h * .42, .4), (.84, .7, h * .72, .7), (.45, .3, h * .94, 1), (0, 0, h * 1.0, 1)], m, fit, (6.0, 4.8, 2.6), .12, 4, seed, .9, tilt=1)
    a = np.arange(96) * 3.75
    for sg in (1, -1):                                           # the two ends cross over the brow and at the back
        for i in range(folds):
            w = .16 * noise(np.stack([a / 22, 0 * a + i + 5 * sg], 1), 1.0, seed)
            u = .75 + i * .82 + sg * (1.15 - .12 * i) * np.sin(a * RAD) + w
            P.append(tube(s.at(a, np.maximum(u, .3), .16 + .10 * (sg > 0) + .5 * w), .52 - .05 * i, 8, m if (i + sg) % 3 else gathered(trim), closed=True, ry=.36))
    P.append(on_top(s, lathe([(1.1, -.25), (1.0, .1), (.5, .22), (0, .25)], 16, m)))
    if badge:
        P.append(plate_badge(badge, 1.5, GILT).xf(s.frame(0, h * .52, .3)))
    return P, dict(front=6.4, side=5.2, back=3.0)


also("ija_tropical", "pith", color="canvas #9a8f66", star="gold #d8a83a rough=.4", badge_disc=None, neck=13, brim=4.0, back=5.0)
also("mu_nan", "pith", color="basket kind=twill #a88a4c size=1.1", trim="cotton #6a6a48", badge="star", vent=False, brim=2.0, back=2.6, height=11, down=(35, 40), net=True)


@hat("mu_tai_beo boonie")
def boonie(fit, color="cotton #5a6040", trim=None, R=5.6, height=9.6, seed=0, star=False):
    """soft cotton hat with a stitched brim"""
    m, h = mt(color, "cotton"), height
    s = cap([(1.0, .1, h * .5, .2), (.96, .1, h * .9, .5), (.90, 0, h, .7), (.5, 0, h + .35, .9), (0, 0, h + .3, 1)], m, fit, (6.4, 5.2, 3.0), .3, 3.2, seed, .5, tilt=1)
    a = np.arange(s.P.shape[1]) * 2 * np.pi / s.P.shape[1]
    e = s.at(np.degrees(a), .1, 0)
    w = (e - s.o) - np.outer((e - s.o) @ s.axis, s.axis)
    q = np.linspace(0, 1, 8)[:, None]
    wv = noise(np.stack([np.cos(a) * 2, np.sin(a) * 2], 1), .9, seed)
    B = e + unit(w) * (R * q)[..., None] - s.axis * (R * (.42 * q + .22 * q ** 2 * (1 + 2.2 * wv)))[..., None]
    B = np.concatenate([B, B[:, :1]], 1)
    P = [s.part(m), slab(B, .16, m, True), s.belt(.1, 1.9, .10, m, sink=.02)] + [tube(B[i][:-1] + s.axis * .07, .05, 4, m, closed=True) for i in (2, 3, 4, 5, 6)] + [tube(B[-1][:-1], .11, 5, m, closed=True)]
    P.append(chin((86, 4.6), r=.12, mat=m, fit=fit, tie=2))
    if star:
        P.append(plate_badge("star", 1.2, "gold").xf(s.frame(0, h * .55, .1)))
    return P, dict(front=6.8, side=5.6, back=3.4)


@hat("tiger_official ho_dau")
def ho_dau(fit, color="silk #17161c", trim=GILT, seed=0):
    """court war cap of the Nguyen mandarins: black silk with gilt plaques, wings and beads"""
    s = cap([(1.0, .2, 3.5), (.98, .3, 7.0, .3), (.80, .1, 9.6, .6), (.75, -.1, 12.5, .8), (.55, 0, 14.0, 1), (0, 0, 14.6, 1)], color, fit, (6.2, 5.0, 2.4), .04, 4, seed, .6, tilt=2)
    P = [s.part(mt(color, "silk")), s.belt(0, 2.0, .16, trim, sink=.03), s.belt(8.8, 9.8, .16, trim, sink=.03)]
    P += [brooch(1.7, "#8a1420", trim).xf(s.frame(0, 6.0, .2))] + [mon("dots", 1.3, trim).xf(s.frame(a, 5.5, .12)) for a in (38, -38, 76, -76, 114, -114, 152, -152)] + [ball(.42, "pearl", 10).move(s.at(a, 2.4, .3)) for a in range(-80, 81, 16)]
    for sg in (1, -1):                                           # small wings
        o = path([(0, 0, 0), (0, 3.0, 1.6), (0, 6.2, 2.4), (0, 7.2, .8), (0, 5.4, -.8), (0, 2.4, -.8)], 30, True)[:, 1:]
        P.append(plate(o * (sg, 1), .14, trim, bevel=.04, plane="yz").rot("z", -sg * 28).move(s.at(sg * 100, 6.0, .0)))
    P += [on_top(s, finial("button", 2, .6, trim))]
    return P, dict(front=6.6, side=5.2, back=2.8)


# ================================================================ Java, Philippines
@hat("blangkon")
def blangkon(fit, color="cloth pat=batik,#1e1a22,#d6c090,#7a4a26 kind=cotton size=.55", trim=None, knob=True, seed=0, pleats=7):
    """fitted batik cap of Java; knob=True: Yogyakarta with the bun behind, False: Solo, flat"""
    s = cap([(1.0, .1, 3), (.99, .15, 5.6, .1), (.88, .05, 7.6, .3), (.6, 0, 9.3, .7), (.25, 0, 9.9, 1), (0, 0, 10.0, 1)], color, fit, (6.6, 5.0, 1.6), .05, 4, seed, .45, relax=9)
    def fn(P, A, U):                                             # folded pleats rise from the temples to the crown
        d = np.abs((A + 180) % 360 - 180)
        g = U * .62 - d * .040
        w = smooth(d, 8, 24) * (1 - smooth(d, 115, 150)) * smooth(U, 1.2, 2.2) * (1 - smooth(U, 7.6, 9.2))
        return .30 * ((g * pleats / 4.2) % 1) * w
    s = s.push(fn)
    P = [s.part(color), s.belt(.02, 1.7, .10, color, sink=.02), s.ringcord(.05, .13, color)]
    if knob:
        k = lathe([(0, -1.7), (1.3, -1.35), (1.75, -.3), (1.6, .8), (.8, 1.6), (0, 1.8)], 18, color).scale((.72, 1.15, 1))
        P.append(k.move(s.at(180, 2.0, .7)))
    else:
        P += [ribbon(hang(s.at(180, 1.6, .2), 5, (-.6, sg * 1.2, .2), 8, fit, .3), 2.4, .12, 1, .1, None, color, seed) for sg in (1, -1)]
    P += [s.cord([(-34, 2.4), (-10, 4.6), (0, 5.2), (10, 4.6), (34, 2.4)], .16, color, off=.08)]
    return P, dict(front=6.9, side=5.3, back=1.9)


@hat("iket udeng destar")
def iket(fit, color="cloth pat=kawung,#2a1c18,#dcc898,#7a4a26 kind=cotton size=.6", trim=None, tips=2, seed=0, height=9.8, tip=6.5, tip_at=None):
    """batik square tied round the head with stiff points. tips: 2 beside the knot (Java, Bali), 1 tall one in front (Malay tanjak)"""
    P, c, s = kerchief(fit, color, (6.4, 4.8, 1.4), "back", seed, roll=0, fold=.14, folds=7, size=1.2, tails=((.8, 5, 4), (-.8, 5, 4)))
    W = Wind(Wind.over(fit, (.95, .95, .95, 1.4)), mat=color)
    for e in ((10, 6, -6, 9), (13, 11, -2, 6)):
        W.lap(e, 4.4, .3, 3, .2, seed=int(e[1]) + seed)
    P += W.done()
    for a in (tip_at if tip_at is not None else ((24, -24) if tips == 2 else (14,))):
        p, d = W.spot(a, 16, -.35)
        L = tip * (1.7 if tips == 1 else 1)
        w = np.linspace(-1, 1, 11)
        G = np.stack([np.stack([-.10 * L * q ** 2 + .30 * np.cos(w * 3.1) * (1 - q), w * (2.9 * (1 - q) ** .8 + .08), 0 * w + q * L], 1) for q in np.linspace(0, 1, 11)])
        P.append(aim(slab(G, .16, color, True), p, (0, d[1] * .5, 1) + d * .22, d))
    return P, c


also("tanjak", "iket", color="cloth pat=flowers,#1f2a4a,#c89a3c,#e8d8a8 kind=silk gold=1 size=.6", tips=1)


@hat("kuluk")
def kuluk(fit, color="velvet #131217", trim=GILT, height=13.0, points=True, seed=0, taper=.90):
    """court hat of the Javanese guards: stiff black cylinder with gold bands and a small crown of points"""
    m, h, k = mt(color, "velvet"), height, taper
    s = cap([(1 - (1 - k) * .3, .1, h * .35, .3), (k, .05, h * .97, .8), (k, 0, h, .8), (k, 0, h, .8), (k * .5, 0, h + .6, 1), (0, 0, h + .8, 1)], m, fit, (6.0, 4.8, 2.6), .02, 4, seed, .6, tilt=2)
    P = [s.part(m), s.belt(0, 2.0, .16, trim, sink=.03), s.ringcord(h * .985, .16, trim), s.belt(h * .72, h * .80, .12, trim, sink=.03)]
    if points:
        P.append(s.belt(1.6, lambda a: 3.0 + 3.4 * np.exp(-(((a + 180) % 360 - 180) / 14) ** 2) + 1.5 * np.abs(np.cos(a * RAD * 6)), .15, trim, n=220, sink=.03))
        P.append(gem(.6, "#0f5a3a", trim).xf(s.frame(0, 3.4, .2)))
    return P, dict(front=6.4, side=5.2, back=3.0)


also("kuluk_white", "kuluk", color="cotton #e8e2d2", points=False, height=14.5)


@hat("wirabraja")
def wirabraja(fit, color="felt #b0201c", trim=GILT, seed=0, height=17.0):
    """red pointed hat of the Yogyakarta guards, shaped like a chilli, tip bent forward"""
    m, h = mt(color, "felt"), height
    s = cap([(1.0, .1, 3.5), (.93, .2, 7, .3), (.72, .1, 10.5, .7), (.42, 0, 14, 1), (.16, 0, h, 1), (0, 0, h + .6, 1)], m, fit, (6.4, 4.8, 1.8), .1, 4, seed, .5, tilt=4)
    L = (s.P - s.o) @ s.T
    q = smooth(L[..., 2], 7, h) * (np.arange(len(s.P)) >= s.k)[:, None]
    L[..., 0] += 6.0 * q ** 2
    L[..., 2] -= 2.5 * q ** 3
    s.P = L @ s.T.T + s.o
    s.measure()
    P = [s.part(m), s.belt(0, 1.6, .14, "cotton #e8e2d2", sink=.03), s.ringcord(1.7, .12, trim), s.cord([(a, 2.0 + 1.1 * (i % 2)) for i, a in enumerate(range(0, 360, 15))], .1, trim, closed=True, off=.06, n=140)]
    return P, dict(front=6.8, side=5.1, back=2.2)


@hat("java_officer_hat")
def java_officer(fit, color="velvet #121116", trim=GILT, seed=0):
    """black pointed hat with stiff brim and gold lace of the Javanese court officers"""
    m = mt(color, "velvet")
    s = cap([(1.0, .1, 3.5), (.95, .2, 7, .4), (.72, .1, 11, .8), (.34, 0, 16, 1), (.06, 0, 20.5, 1), (0, 0, 20.8, 1)], m, fit, (6.4, 5.0, 2.6), .06, 4, seed, .5, tilt=8)
    c = cuff(s, lambda a: 5.0 + 3.0 * np.cos(a * RAD) ** 2, 3.6, .25, .3, m, ((90, 14), (270, 14)))
    P = [s.part(m), c, tube(c.grid[-1][:-1], .16, 6, trim, closed=True), s.belt(5.0, 6.0, .1, trim, sink=.02)] + [s.cord([(a, 5.5), (a, 12), (a, s.top - .4)], .10, trim, off=.05) for a in range(0, 360, 60)]
    P.append(on_top(s, finial("button", 2, .4, trim)))
    return P, dict(front=6.8, side=5.4, back=3.0)


also("peta_cap", "ija_field_cap", color="cotton #7f7a52", star="#b01f18", neck=12.0)


@hat("pemuda_band")
def pemuda(fit, color="cotton #ece7dc", trim="cotton #b01c1c", seed=0):
    """red and white head band of the Indonesian fighters of 1945"""
    P, s = headband(fit, color, 4.4, (7.2, 5.6, 3.0), tails=(12, 9), seed=seed)
    P.append(s.belt(2.15, 4.38, .04, mt(trim, "cotton"), sink=.02))
    return P, None


@hat("salakot")
def salakot(fit, color="basket kind=twill #8a5a2c lacquer=.7 size=.8", trim="silver", R=17.5, H=10.5, seed=0, style="dome"):
    """Philippine hat of lacquered rattan or gourd with silver mounts and spike. style: dome, cone"""
    pr = [(0, 0), (R * .32, -H * .10), (R * .62, -H * .36), (R * .86, -H * .72), (R, -H)] if style == "dome" else [(0, 0), (R * .3, -H * .28), (R * .65, -H * .64), (R, -H)]
    s = wide(pr, 16.0, .4, 3, seed=seed)
    P = [s.part(color, u0=-.05, uv="flat"), s.part("basket kind=twill #a88a50", u1=0, uv="flat"), headring(fit), s.ringcord(.05, .28, trim, off=0)]
    P += [on_top(s, lathe([(4.2, -.85), (4.1, -.55), (2.6, -.1), (1.2, .25), (.9, .8), (1.1, 1.2), (.5, 1.7), (.4, 2.6), (0, 4.4)], 28, trim)), s.belt(s.top * .40, s.top * .47, .08, trim, sink=.02)]
    P += [rib(s, a, .4, s.top * .40, .8, .08, trim, .5) for a in range(0, 360, 45)]
    P.append(chin((86, 5.0), w=1.1, r=.09, mat="cotton #7a1f1c", fit=fit, tie=5))
    return P, dict(front=6, side=4.8, back=2.8)


# ================================================================ Africa, America, Oceania: shared shapes
def coat(part, n=3000, L=1.5, color="#5a3a22", flow=(0, 0, -1), lift=.35, seed=0, w=.045, tint=None, fall=.15, curl=.03, seg=2, vary=.35, share=None, root=.5, tip=1.15):
    """hair on any part: it lies along flow (a direction, or fn(points, normals) -> directions) and stands off by lift; share(points) -> length factor 0..1 (0 = bald)"""
    rng = RNG(seed + 6)
    T, _ = part.tris()
    A, B, C = (part.v[part.lv[T[:, i]]] for i in range(3))
    X = np.cross(B - A, C - A)
    ar = np.linalg.norm(X, axis=1)
    if share is not None:
        ar = ar * np.clip(share((A + B + C) / 3), 0, 1) ** .5
    k = rng.choice(len(T), n, p=ar / ar.sum())
    u, v = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    p = A[k] * (1 - u) + B[k] * u * (1 - v) + C[k] * u * v
    N = unit(X[k])
    F = np.broadcast_to(flow(p, N) if callable(flow) else np.asarray(flow, float), (n, 3))
    F = unit(F - N * (F * N).sum(1, keepdims=True) + 1e-6)
    l = L * rng.uniform(1 - vary, 1 + vary, n) * (1 if share is None else np.clip(share(p), 0, 1))
    m = l > .02
    return strands((p - N * .05)[m], (F + N * lift + rng.normal(0, .18, (n, 3)))[m], l[m], N[m], w, seg, fall, curl, "fur " + color, seed, None if tint is None else np.asarray(tint(p, rng)).reshape(n, -1)[m], root=root, tip=tip)


def spots(size=2.3, dark=.13, mid=.72):
    """hair tint of a leopard: fn(points) for coat(), or by_place(a, u, rng) for fur() -> colour factors"""
    def f(p, rng=None):
        p = np.asarray(p, float)
        q = np.stack([np.arctan2(p[:, 1], p[:, 0] - Skull.X) * 9.5, p[:, 2]], 1) / size
        q[:, 0] += .5 * (np.floor(q[:, 1]) % 2)
        i = np.floor(q)
        d = q - i - .5 + .16 * np.stack([noise(i * 3.1, 1, 1), noise(i * 3.1, 1, 2)], 1)
        r, g = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
        ring_ = (np.abs(r - .29) < .10) & (np.sin(g * 4 + i[:, 0] * 2 + i[:, 1]) > -.55)
        return np.where(ring_, dark, np.where(r < .2, mid, 1.0))[:, None] * np.ones(3)
    return f


def pied(*cs):
    """hair tint that mixes several colours strand by strand; the first is the colour of the material"""
    c = np.array([mat.rgb(x) for x in cs])
    return lambda p, rng: c[rng.integers(0, len(c), len(p))] / np.maximum(c[0], .004)


def fur_band(fit=(1, 1), color="#5a3c26", w=4.6, band=(6.4, 5.0, 2.4), L=.9, t=.55, n=4600, tint=None, seed=0, a0=0, a1=360):
    """a padded band of short fur round the brow -> (parts, Shell)"""
    s = crown([(1, -.10, w), (1, -.12, w * .5), (1, -.10, 0), (1, .04, 0), (1, t, .5), (1, t * 1.35, w * .5), (1, t, w - .5), (1, .04, w)], band, fit, .45, relax=30, n=96)
    rng = RNG(seed)
    a, u = s.spots(n, .05, w + t, rng)
    p, N = s.at(a, u, -.04), s.normal(a, u)
    S = unit(np.cross((0, 0, 1.0), N))
    D = S * .75 + N * .34 + rng.normal(0, .16, (n, 3))
    return [s.part("fur " + color), strands(p, D, L * rng.uniform(.6, 1.2, n), N, .05, 2, .2, .02, "fur " + color, seed, None if tint is None else tint(p, rng), root=.55)], s


def brim_(s, W=8.0, rise=0.0, u=.15, t=.3, mat_="felt #17151a", under=None, rim=0.0, rim_mat=None, rows=9, wave=0.0, seed=0, power=1.5):
    """a brim growing out of the band edge of a crown. W: width in cm (number or fn(a in degrees)); rise: how high its rim is over the band line: number, or fn(a, q) with q = 0..1 outwards.
    under: lining, rim: radius of a cord round the edge -> (parts, grid of points from the crown outwards)"""
    n = s.P.shape[1]
    a = np.arange(n + 1) * 360.0 / n
    e = s.at(a, u, -.05)
    w = (e - s.o) - np.outer((e - s.o) @ s.axis, s.axis)
    q = np.linspace(0, 1, rows)[:, None]
    ww = np.broadcast_to(W(a) if callable(W) else float(W), a.shape)
    z = rise(a[None], q) if callable(rise) else rise * q ** power
    if wave:
        z = z + wave * q ** 1.5 * noise(np.stack([np.cos(a * RAD) * 3, np.sin(a * RAD) * 3], 1), 1.6, seed)[None]
    B = e + unit(w) * (ww * q)[..., None] + s.axis * np.broadcast_to(z, (rows, n + 1))[..., None]
    P = [slab(B, t, mat_, True)]
    if under:
        P.append(slab(B[1:] - s.axis * (t * .5 + .05), .08, under, True))
    if rim:
        P.append(tube(B[-1][:-1], rim, 7, rim_mat or mat_, closed=True))
    return P, B


def plumage(s, rows, seed=0):
    """rows of feathers on a Shell. rows: dicts with u (height), n, L, w, color and lift (0 = lying along the surface upwards, 1 = standing off, -1.. downwards), a0, a1, tip, bars, bend, splay, kind='plume' for ostrich"""
    out, rng = [], RNG(seed + 17)
    for k, r in enumerate(rows):
        r = {**dict(n=20, L=14, w=3.0, color="#3a2c20", lift=.3, a0=0, a1=360, tip=None, bars=None, bend=.12, splay=0.0, jit=.10, kind="feather", down=.10, point=.3), **r}
        cs = r["color"] if isinstance(r["color"], (list, tuple)) else [r["color"]]
        F = []
        for i in range(max(3, len(cs))):
            c, L = cs[i % len(cs)], r["L"] * (1 + .10 * ((i * 7) % 3 - 1))
            F.append(plume(L, r["w"], r.get("droop", .8), r.get("m", 220), c, seed=seed + i + 9 * k) if r["kind"] == "plume" else feather(L, r["w"], r["bend"], c, r["tip"], r["bars"], seed + i + 9 * k, splits=2, down=r["down"], point=r["point"], seg=9))
        ring_ = r["a1"] - r["a0"] >= 359
        for i, a in enumerate(np.linspace(r["a0"], r["a1"], r["n"], endpoint=not ring_) + (180 / r["n"] if ring_ and k % 2 else 0)):
            j = rng.normal(0, r["jit"], 3)
            m = s.frame(a, r["u"] + 2 * j[0], .1)
            N, Y, Z = m[:3, 0], m[:3, 1], m[:3, 2]
            l = (r["lift"] + j[1] * .6) * np.pi / 2
            d = Z * math.cos(l) + N * math.sin(l) + Y * (j[2] + r["splay"] * math.sin(a * RAD))
            out.append(aim(F[i % len(F)], m[:3, 3], d, N * math.cos(l) - Z * math.sin(l)))
    return join(out)


def ramhorn(size=1.0, mat_="gold", side=1, r=1.05, turns=1.25, rings=16, drift=1.6):
    """a curled ram's horn growing up from the origin, outwards, down and round; side 1 = left"""
    t = np.linspace(0, 1, 50)
    a = np.pi * (1 - 2 * turns * t)
    R = 2.6 * (1 - t) ** .8 + .45
    P = np.stack([drift * t ** 1.3, side * (2.6 + .45 + R * np.cos(a)), R * np.sin(a) * 1.05], 1) * size
    P[:, 1] -= side * (R[0] * math.cos(a[0]) + 3.05) * size
    return horn(P, r * size, .16 * size, rings, mat_, 60)


def cowrie(r=.45, mat_="ivory #e4dcc4"):
    """a cowrie shell with its slit to +x"""
    a, e = np.meshgrid(np.arange(14) * 2 * np.pi / 14, np.linspace(-90, 90, 9) * RAD)
    y, z = np.cos(e) * np.cos(a), np.sin(e)
    x = np.cos(e) * np.sin(a)
    x = np.where(x > 0, x - .75 * np.exp(-(y / .20) ** 2) * (1 - z ** 4), x * .3)
    return sheet(np.stack([x * .62, y * .72, z], -1) * r, mat_)


def amulet(kind=0, size=1.0, seed=0):
    """West African talisman, looking to +x: 0 leather packet, 1 gold foil with a boss, 2 red cloth packet, 3 little horn, 4 round of cowries, 5 silver box"""
    k = size
    if kind in (0, 2, 5):
        m = ("leather #7a4420", None, "leather #8a1f1a", None, None, "silver #b8b4a8 rough=.45")[kind]
        g = ("leather #3a2012", None, "gold", None, None, "leather #20140e")[kind]
        b = box(.55 * k, 1.9 * k, 1.9 * k, m, .16 * k).move(.26 * k, 0, 0)
        q = .72 * k
        return b + join([tube([(.56 * k, -q, sg * q), (.60 * k, 0, 0), (.56 * k, q, -sg * q)], .07 * k, 5, g) for sg in (1, -1)]) + tube([(.56 * k, -q, -q), (.56 * k, q, -q), (.56 * k, q, q), (.56 * k, -q, q)], .06 * k, 5, g, closed=True)
    if kind == 1:
        return lathe([(1.15 * k, 0), (1.12 * k, .10), (.95 * k, .16), (.80 * k, .10), (.55 * k, .16), (.42 * k, .38), (0, .46)], 24, "gold").rot("y", 90) + tube(np.stack([0 * np.arange(20) + .14, np.cos(np.arange(20) * np.pi / 10) * k * 1.02, np.sin(np.arange(20) * np.pi / 10) * k * 1.02], 1), .07 * k, 5, "gold", closed=True)
    if kind == 3:
        return horn([(.2, 0, 1.0 * k), (.7 * k, 0, -.2 * k), (.6 * k, .1, -1.6 * k), (.1 * k, .2, -2.7 * k)], .52 * k, .08, 8, "horn #2a1c14", 16) + lathe([(.0, -.2), (.58 * k, -.1), (.62 * k, .5 * k), (.0, .6 * k)], 12, "cotton #9a1c1a").move(.2, 0, .75 * k)
    return join([cowrie(.5 * k).rot("x", -q).move(.12, .75 * k * math.sin(q * RAD), .75 * k * math.cos(q * RAD)) for q in range(0, 360, 60)]) + ball(.36 * k, "leather #6a1c16", 10, (.6, 1, 1)).move(.1, 0, 0)


def trail(p):
    """marks a long hanging part: below the chin it follows neck, chest and hips instead of the head (see finish)"""
    p = p.copy()
    p.at["trail"] = np.ones(len(p.v))
    return p


# ================================================================ Africa
@hat("zulu")
def zulu(fit, color="#b98a4c", trim="#17120f", ring_=False, band_=True, flaps=True, crane=1, widow=2, ball_=0, tails=(), seed=0, spotted=True, w=4.6, cow=0):
    """headgear of the Zulu regiments. band_: fur of the brow band (color; spotted=True: leopard), ring_: polished head ring of married men, flaps: monkey skin on the cheeks,
    crane: tall blue feathers, widow: bunches of long black widowbird feathers, ball_: number of ostrich feathers, cow: white cow-tail tuft"""
    P, rng = [], RNG(seed)
    c = hexa(color)
    if band_:
        B, s = fur_band(fit, c, w, tint=spots(2.0) if spotted else None, seed=seed)
        P += B
    else:
        s = crown([(1, -.1, 4), (1, 0, 0), (1, .1, 4)], (6.4, 5.0, 2.4), fit, .4)
    if ring_:
        W = Wind(Wind.over(fit, (.3, .3, .3, .3)))
        r = np.array([W.spot(a, 53 - 8 * math.cos(a * RAD), .3)[0] for a in range(0, 360, 6)])
        P += [tube(r, 1.05, 14, "lacquer %s rough=.22" % hexa(trim), closed=True), tube(r + (0, 0, -.85), .75, 10, "hair #17120f", closed=True)]
    if flaps:
        for sg in (1, -1):
            D = drop(lambda q: s.at(q, .3, .1), lambda q: 8.0 - .02 * np.abs(np.abs(q) - 74) ** 1.6, *sorted((sg * 56, sg * 92)), rows=8, n=9, fit=fit, folds=0, fold=0, hug=.6, gap=.55, flare=.02)
            f = slab(D[::-1], .22, "fur #453a30")
            P += [f, coat(f, 1100, 1.7, "#574a3e", (0, 0, -1), .28, seed, tint=pied("#574a3e", "#2a231d", "#8a7a66"))]
    for i in range(crane):
        a = (4, -14, 22)[i % 3]
        P.append(aim(feather(33 - 3 * i, 2.6, .20, "#66727f", tip="#23262c", seed=seed + i, splits=1, point=.9), s.at(a, w * .8, .4), (-.10, a * .006, 1), (1, a * .01, 0)))
    for i in range(widow):                                       # sakabula: long, soft, black
        a = (128, -128, 160, -160)[i % 4]
        p, n = s.at(a, w * .7, .3), 95
        d = s.normal(a, w * .7) * .75 + (-.10, 0, 1.15)
        P.append(strands(p + rng.normal(0, .28, (n, 3)), d + rng.normal(0, .17, (n, 3)), rng.uniform(17, 31, n), None, .17, 8, .80, .02, "fur #131110", seed + i, root=.7, tip=1.3, turn=.7))
        P.append(ball(.75, "rope #6a4a2c", 10, (1, 1, .8)).move(p))
    if ball_:                                                    # great pompon of ostrich feathers
        o = np.array([-3.0, 0, 13.5])
        q = np.arange(ball_) + .5
        h = 1 - 1.35 * q / ball_
        an = q * 2.39996
        D = np.stack([np.sqrt(1 - h * h) * np.cos(an) - .15, np.sqrt(1 - h * h) * np.sin(an), h], 1)
        F = [plume(14.5 + i, 9.0, 1.0, 230, hexa(trim), seed=i) for i in range(4)]
        P += [aim(F[i % 4], o + unit(d) * 1.5, d, np.cross(unit(d), (math.sin(i * 1.7), math.cos(i * 1.7), .4))) for i, d in enumerate(D)]
    if cow:
        P.append(tuft(s.at(0, w * .75, .5), (.5, 0, 1), 8.5, "#e6dfd0", 340, .6, .5, seed=seed))
    for a, L in tails:
        X = hang(s.at(a, w * .5, .4), L, s.normal(a, 2) * .8, 14, fit, 1.0)
        P.append(boa(X, np.linspace(.8, .35, 14), 1.2, 1500, c, False, tint=spots(2.0) if spotted else None, seed=seed))
    return P, None if not ball_ else dict(front=7, side=5.5, back=3)


also("zulu_ring isicoco", "zulu", band_=False, ring_=True, flaps=False, crane=0, widow=0)
also("zulu_veteran", "zulu", color="#4a3020", spotted=False, ring_=True, flaps=False, crane=1, widow=0, tails=((165, 15), (198, 12)))
also("zulu_chief", "zulu", color="#b98a4c", ring_=False, flaps=False, crane=2, widow=0, ball_=0, tails=((170, 16), (190, 13)))
also("zulu_ostrich", "zulu", color="#4a3020", spotted=False, flaps=False, crane=0, widow=0, ball_=15, trim="#1c1613")
also("zulu_rebel", "zulu", color="#5a4632", spotted=False, flaps=False, crane=0, widow=0, cow=1)
also("basotho_ostrich", "zulu", color="cotton #6a4a2c", spotted=False, band_=False, flaps=False, crane=0, widow=0, ball_=18, trim="#17120f")


@hat("ngoni")
def ngoni(fit, color="#15120f", trim="#e6ddca", seed=0):
    """Ngoni war headdress: a helmet of cock and ostrich feathers, white ones in the middle"""
    s = cap([(1.0, .2, 3.5), (.93, .3, 6.5, .4), (.62, .2, 9.4, .8), (.25, 0, 10.6, 1), (0, 0, 10.8, 1)], "fur " + color, fit, (6.6, 5.0, 2.0), .1, 3, seed, .5)
    P = [s.part("fur " + color)] + fur_band(fit, "#6a4a30", 2.6, (6.2, 4.8, 1.8), .8, .5, 2400, seed=seed)[0]
    P.append(plumage(s, [dict(u=1.8, n=34, L=12, w=2.4, color=[color, "#241b15"], lift=.62, bend=.5, down=0), dict(u=4.4, n=26, L=12.5, w=2.4, color=[color, "#2a1f17"], lift=.60, bend=.5, down=0), dict(u=7.2, n=16, L=13, w=2.4, color=[color], lift=.5, bend=.45, down=0),
                         dict(u=9.0, n=9, L=15, w=7.5, color=[trim, color, color], lift=.55, kind="plume", droop=1.0, m=230)], seed))
    return P, dict(front=6.5, side=5, back=2)


@hat("mokorotlo basotho_hat")
def mokorotlo(fit, color="#c9ab6a", trim="#7a5a30", seed=0):
    """plaited grass hat of the Basotho with its topknot"""
    s = wide([(0, 0), (3.0, -1.4), (8.5, -6.4), (13.0, -9.2), (18.5, -11.6)], 18.5, .35, 3, bumps=.2, seed=seed)
    P = [s.part("basket kind=braid %s" % color, u0=-.05, uv="polar"), s.part("basket kind=braid %s" % color, u1=0, uv="polar"), headring(fit), s.ringcord(.05, .3, "straw " + trim, off=0, twist=True)]
    P += [s.ringcord(s.top * q, .22, "straw " + trim, off=.05, twist=True) for q in (.32, .62)]
    top_ = [rope(np.array([(0, 0, 0), (0, 0, 2.2)]) , .5, 3, 2, mat="straw " + trim)]
    for q in range(4):                                           # four loops
        c, d = math.cos(q * np.pi / 2), math.sin(q * np.pi / 2)
        top_.append(rope(path([(0, 0, 1.6), (c * 1.3, d * 1.3, 2.4), (c * 2.0, d * 2.0, 3.8), (c * 1.2, d * 1.2, 5.0), (0, 0, 5.4)], 18), .34, mat="straw " + trim))
    return P + [on_top(s, join(top_ + [ball(.6, "straw " + trim, 10).move(0, 0, 5.5)]))], dict(front=6, side=4.8, back=2.8)


@hat("lion_mane gofer")
def lion_mane(fit, color="#8f6236", trim="#2c1d12", L=12.0, seed=0, band="#8a1c1a", n=4200, long_=1.6):
    """Ethiopian warrior's diadem of lion's mane (gofer): hair stands round the brow and falls behind"""
    P, s = headband(fit, "cloth %s kind=velvet" % band, 3.2, (7.0, 5.4, 3.0), .3, None, seed=seed)
    rng = RNG(seed + 2)
    a, u = rng.uniform(0, 360, n), rng.uniform(.5, 3.0, n)
    p, N = s.at(a, u, 0), s.normal(a, u)
    d = np.abs((a + 180) % 360 - 180)
    q = smooth(d, 55, 130)[:, None]
    D = N * rng.uniform(.45, 1.05, (n, 1)) + np.array([0, 0, 1.0]) * (1.15 - 1.15 * q) + rng.normal(0, .17, (n, 3))
    l = L * rng.uniform(.55, 1.1, n) * (1 + (long_ - 1) * q[:, 0])
    P.append(strands(p, D, l, N, .06, 8, .62, .05, "fur " + color, seed, pied(color, color, "#b58850", trim, "#5a3a20")(p, rng), root=.55, tip=1.25, fit=fit, gap=.8, freq=1.0))
    P += [s.belt(.55, 1.0, .12, "gold", sink=.02), s.belt(2.3, 2.7, .12, "gold", sink=.02)]
    return P, dict(front=9, side=6, back=2)


@hat("zabagna lion_cap")
def zabagna(fit, color="wool #8c7c50", trim="leather #14100d", mane="#8a6a44", seed=0, band="wool #d8ccac"):
    """khaki cap of the Ethiopian Imperial Guard with lion's mane round the crown"""
    P, c = pahlavi(fit, color, trim, 9.0, "star", (6.6, 5.2, 3.0), 5.4, 26, 1.02, braid_=band, seed=seed)
    s = cap([(1.0, .15, 4), (1.02, .2, 9.0, .5), (.5, 0, 9.4, .8), (0, 0, 9.4, 1)], "wool", fit, (6.6, 5.2, 3.0), 0, room=.5, tilt=1)
    rng = RNG(seed)
    n = 3600
    a, u = rng.uniform(0, 360, n), rng.uniform(4.2, 9.6, n)
    D = s.normal(a, np.minimum(u, 8)) * rng.uniform(.25, .75, (n, 1)) + s.axis * 1.1 + rng.normal(0, .12, (n, 3))
    P.append(strands(s.at(a, u, .05), D, rng.uniform(3.6, 7.0, n), s.normal(a, np.minimum(u, 8)), .055, 4, .32, .04, "fur " + mane, seed, pied(mane, mane, "#b8935c", "#3a2818")(a, rng), root=.5, tip=1.25))
    P.append(s.belt(3.4, 4.3, .22, "gold", sink=.02))
    return P, c


@hat("ethiopian_horn kallacha")
def kallacha(fit, color="cloth pat=flowers,#7a1c1c,#d9ac4a,#e8dcc0 kind=silk gold=1 size=.45", trim="silver", seed=0, wrap=None, L=7.5):
    """brow band with a horn of silver on the forehead, tied behind with long ends (Yejju and Oromo chiefs). wrap: cloth of a turban under it"""
    if wrap:
        P, c = turban(fit, wrap, style="round", turns=5, w=5.0, t=.5, bulk="small", seed=seed, tails=((168, -6, 16, 6),))
        s = crown([(1, -.1, 4), (1, 0, 0), (1, .1, 4)], (6.8, 5.4, 3.0), fit, 1.9)
        p, n = s.at(0, 2.4, 0), np.array([1.0, 0, .25])
    else:
        P, s = headband(fit, color, 4.0, (7.0, 5.4, 3.0), .25, tails=(21, 16), tail_w=3.6, seed=seed)
        c, p, n = None, s.at(0, 2.0, .15), s.normal(0, 2.0)
        P += [s.ringcord(.3, .12, "gold", off=.15), s.ringcord(3.7, .12, "gold", off=.15)]
    F = np.array(unit(n + (0, 0, .55)))
    k = lathe([(2.2, -.2), (2.15, .15), (1.5, .55), (1.25, .7), (1.35, 1.0), (1.05, 1.3), (.95, 2.0), (1.05, 2.3), (.7, 2.6), (.5, L * .7), (.62, L * .78), (.3, L * .86), (0, L)], 26, trim)
    P.append(aim(k, p, F, (0, 0, 1)))
    P += [tube(path([p + (0, sg * .8, .1), s.at(sg * 14, 2.6, .5), s.at(sg * 34, 3.0, .3)], 14), .14, 6, trim) for sg in (1, -1)]
    return P, c


also("oromo", "kallacha", wrap="cloth pat=stripes,#e6dfd0:1.4,#a3241c:.5,#e6dfd0:.4,#1c1a1a:.4 kind=cotton pleat=1", L=6.0)
also("gobi", "topi", color="cloth pat=boteh,#e6dcc0,#a3281c,#1f5a3a,#1c2a6a kind=cotton size=.6", height=10.4, taper=.92, band=(6.2, 4.8, 2.4))
also("chechia", "fez", color="felt #a81f1c", height=12.5, taper=.97, soft=.5, tassel=13, side=165, trim="#1c2a6a", lean=12)
also("force_publique", "fez", color="felt #9c1c1a", height=11.5, taper=.92, tassel=9, side=100, trim="#16161c", soft=.2)


@hat("malafa fulani_hat")
def malafa(fit, color="#c2a05e", trim="leather #6a2a18", R=21.0, H=13.5, seed=0):
    """broad conical straw hat of the Fulani and Hausa, covered with leather strips"""
    s = wide([(0, 0), (1.8, -1.6), (6.2, -6.6), (10.0, -9.6), (15.5, -11.6), (R, -H)], 20.0, .4, 4, bumps=.4, seed=seed)
    P = [s.part("basket kind=coil %s size=1.4" % color, u0=-.05, uv="polar"), s.part("basket kind=coil %s size=1.4" % color, u1=0, uv="polar"), headring(fit, mat_=trim)]
    P += [rib(s, a, .1, s.top - .2, 2.4, .14, trim, .8) for a in range(0, 360, 45)] + [s.belt(-.05, 1.7, .16, trim, sink=.02), s.belt(s.top * .46, s.top * .56, .16, trim, sink=.02), s.belt(s.top * .86, s.top - .05, .2, trim, sink=.02), s.ringcord(.02, .30, trim, off=0)]
    P += [studs(s, [(a, s.top * .51) for a in range(0, 360, 15)], .22, "brass", .12)]
    P += [on_top(s, lathe([(1.0, -.5), (.85, .2), (.5, .9), (.75, 1.6), (.4, 2.3), (0, 2.6)], 16, trim)), chin((86, 5.0), w=1.3, r=.12, mat=trim, fit=fit, tie=8)]
    return P, dict(front=6, side=4.8, back=2.8)


def talismans(s, u=3.0, n=9, a0=-80, a1=80, kinds=(0, 1, 2, 5, 3), size=1.0, off=.05, seed=0):
    """a row of amulets on a cap"""
    return [amulet(kinds[i % len(kinds)], size, seed + i).xf(s.frame(a, u + .15 * math.sin(i * 5), off)) for i, a in enumerate(np.linspace(a0, a1, n))]


@hat("ashanti")
def ashanti(fit, color="leather #7a2018", trim="gold", horns=1.15, plumes=13, plume_="#a8763a", seed=0, cowries=True, amulets=True, eagle=0, high=0.0):
    """Ashanti captain's war cap (Bowdich, 1817): gilded ram's horns in front, immense feathers to both sides, amulets, chin bands of cowries. eagle: number of straight eagle feathers instead"""
    s = cap([(1.0, .2, 3.5), (.94, .3, 6.5 + high, .5), (.70, .2, 9.6 + high, .8), (.3, 0, 11.2 + high, 1), (0, 0, 11.4 + high, 1)], mt(color, "leather"), fit, (6.4, 4.8, 1.8), .12, 3, seed, .6)
    P = [s.part(mt(color, "leather")), s.belt(.05, 1.6, .16, "leather #2a1710", sink=.03), s.belt(1.75, 2.1, .16, trim, sink=.02)]
    P += [s.cord([(a, 2.2), (a, s.top * .6), (a, s.top - .1)], .12, trim, off=.03) for a in range(22, 360, 45)]
    for sg in (1, -1):
        m = s.frame(sg * 13, 3.4, -.2)
        P.append(ramhorn(horns, trim, sg).rot("z", sg * 14).move(m[:3, 3]))
        P.append(lathe([(1.5, -.3), (1.5, .25), (1.15, .5), (0, .5)], 18, "leather #2a1710").xf(aim_m(m[:3, 3], (0, 0, 1), (1, 0, 0)) @ np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1.0]])))
    P.append(brooch(1.5, "#7a0f18", trim, beads=trim).xf(s.frame(0, 3.7, .15)))
    if amulets:
        P += talismans(s, 4.4, 8, 48, 312, seed=seed, size=.85) + talismans(s, 7.6, 5, 60, 300, (1, 0, 2), .75, seed=seed)
    o = s.P[-1, 0] - s.axis * 1.2
    if plumes:
        F = [plume(30 + 3 * (i % 3), 11, .95, 250, plume_, seed=i, tip=mix_(plume_, "#3a2412", .7) if i % 2 else None) for i in range(4)]
        for i, q in enumerate(np.linspace(-78, 78, plumes)):
            d = np.array([-.10 - .12 * (i % 2), math.sin(q * RAD), .25 + math.cos(q * RAD)])
            P.append(aim(F[i % 4], o + (-.8 * (i % 2), math.sin(q * RAD) * 3.2, 0), d, (-.5 if i % 2 else .25, math.sin(q * RAD) * 1.6, -.2)))
    if eagle:
        F = [feather(24 + 2 * (i % 3), 4.8, .14, "#4a3424", tip="#1c1410", bars="#8a6f4c", seed=i, point=.2) for i in range(4)]
        for r_ in range(2):
            for i, q in enumerate(np.linspace(-84, 84, eagle - r_)):
                P.append(aim(F[(i + r_) % 4].scale(1 - .2 * r_), o + (-1.6 + r_ * 1.4, math.sin(q * RAD) * 4.4, -.6), (-.22 + .12 * r_, math.sin(q * RAD), .12 + math.cos(q * RAD)), (1, 0, .1)))
    if cowries:
        k = skull(fit)
        for sg in (1, -1):
            pts = np.array([k.ring(np.array([q[0] * RAD * sg]), np.array([q[1]]), .35)[0] for q in ((86, 4.0), (82, .5), (76, -4.2), (56, -7.6), (32, -9.4))] + [(6.4, 0, -10.8)])
            X = path(pts, 24)
            P += [strap(X, 1.5, .14, "leather #4a2214"), join([cowrie(.52).xf(aim_m(p + n * .22, n, t)) for p, n, t in zip(X[1:-1:1], unit((X[1:-1] - (Skull.X, 0, 0)) * (1, 1, .15)), unit(np.gradient(X, axis=0))[1:-1])])]
    return P, dict(front=6.6, side=5.0, back=2.0)


also("asafo", "ashanti", plumes=0, eagle=0, color="cloth #6a3a1c kind=canvas", horns=1.0)
also("ashanti_scout kwadwom", "ashanti", plumes=0, eagle=11, horns=1.5, color="leather #4a2a18")
also("swordbearer ntakerakye", "ashanti", plumes=0, eagle=15, horns=.85, amulets=False, cowries=False, color="cloth #1c1512 kind=velvet")


@hat("ashanti_helmet krobonkye")
def krobonkye(fit, color="leather #8a5a34", trim="gold", seed=0, feathers=True, fur_="#7a5432"):
    """Ashanti helmet of antelope skin, its front covered with embossed gold, with ear flaps"""
    s = cap([(1.0, .25, 3.0), (.97, .45, 6.5, .4), (.80, .4, 9.8, .7), (.46, .1, 12.2, 1), (0, 0, 12.8, 1)], color, fit, (5.6, 4.4, 1.6), .12, 3, seed, .7, tilt=2)
    P = [s.part(mt(color, "leather"))]
    b = s.part("fur " + fur_)
    P.append(coat(b, 4200, .7, fur_, (-.4, 0, -1), .22, seed, w=.05, share=lambda p: ((np.abs(np.degrees(np.arctan2(p[:, 1], p[:, 0] + .6))) > 58) | (p[:, 2] < 5.0)).astype(float)))
    hi = lambda a: 3.0 + 6.2 * np.exp(-(np.abs(a) / 44) ** 2.6)
    P.append(s.belt(.5, hi, .20, trim, -58, 58, 48, seg=9, sink=.03, bulge=.05))
    for a, u, r, k in ((0, 5.6, 2.1, "sun"), (30, 4.4, 1.3, "disc"), (-30, 4.4, 1.3, "disc"), (17, 1.9, .75, "disc"), (-17, 1.9, .75, "disc"), (0, 1.7, .75, "disc"), (36, 1.7, .75, "disc"), (-36, 1.7, .75, "disc"), (50, 2.2, .7, "disc"), (-50, 2.2, .7, "disc"), (17, 7.0, .7, "disc"), (-17, 7.0, .7, "disc")):
        P.append(plate_badge(k, r, trim).xf(s.frame(a, u, .2)))
    P += [s.cord([(-56, .8), (0, .8), (56, .8)], .10, trim, off=.22), s.cord([(q, hi(q) - .35) for q in np.linspace(-55, 55, 15)], .10, trim, off=.22, n=60)]
    for sg in (1, -1):
        m = s.frame(sg * 60, 8.6, 0)
        P.append(ramhorn(.72, trim, sg).rot("z", sg * 35).move(m[:3, 3]))
        D = drop(lambda q: s.at(q, .4, .1), lambda q: 9.5 - .03 * np.abs(np.abs(q) - 86) ** 1.5, *sorted((sg * 64, sg * 108)), rows=8, n=10, fit=fit, folds=0, fold=0, hug=.5, gap=.6)
        f = slab(D[::-1], .3, "leather #7a4c2c")
        P += [f, coat(f, 900, .7, fur_, (0, 0, -1), .22, seed), studs_on(D, 3, 3, .42, trim, .22, edge=.2)]
    if feathers:
        P.append(plumage(s, [dict(u=10.8, n=11, L=15, w=3.6, a0=70, a1=290, color="#e0d6c0", tip="#2a1c12", lift=.22, bend=.2), dict(u=11.6, n=8, L=11, w=3.2, a0=80, a1=280, color="#9a1f1c", lift=.12, bend=.2)], seed))
    P.append(chin((84, 2.0), w=1.2, r=.12, mat="leather #4a2a18", fit=fit))
    return P, dict(front=6.0, side=1, back=1.8)


@hat("akan_cap")
def akan_cap(fit, color="velvet #17131a", trim="gold", seed=0):
    """black velvet cap of an Akan chief with gilded wooden stars, moons and shells"""
    s = cap([(1.0, .1, 3), (.98, .15, 6.0, .3), (.72, .1, 9.0, .7), (.3, 0, 10.4, 1), (0, 0, 10.6, 1)], color, fit, (6.8, 5.4, 2.8), .06, 3, seed, .5)
    P = [s.part(mt(color, "velvet")), s.belt(.05, 1.5, .16, trim, sink=.02), s.ringcord(.1, .14, trim), s.ringcord(1.45, .14, trim)]
    P += [plate_badge(("sun", "crescent", "star", "crescent")[i % 4], (2.0, 1.5, 1.3, 1.5)[i % 4], trim).xf(s.frame(i * 45, 4.4 + .4 * (i % 2), .1)) for i in range(8)]
    P += [plate_badge(("star", "disc")[i % 2], .9, trim).xf(s.frame(i * 45 + 22, 7.6, .1)) for i in range(8)] + [on_top(s, finial("lotus", 4.2, .55, trim))]
    return P, dict(front=7.2, side=5.8, back=3.2)


@hat("mpu")
def mpu(fit, color="cloth pat=net,#b0905a kind=linen size=.85", trim="ivory #e0d2ae", claws=9, seed=0, height=11.0, flat=False):
    """knotted raffia cap of the Kongo nobles, tight to the head, with leopard claws. flat: the taller form with a level top"""
    h = height
    s = cap([(1.0, .15, h * .45), (.96, .15, h * .82, .4), (.90, .05, h, .7), (.5, 0, h * 1.03, .9), (0, 0, h * 1.04, 1)] if flat else [(1.0, .12, h * .32), (.90, .15, h * .62, .4), (.58, .12, h * .88, .8), (.22, .05, h * .98, 1), (0, 0, h, 1)], color, fit, (6.4, 4.9, 2.2), .05, 3, seed, .4)
    m = "cloth pat=net,%s kind=linen size=.85" % color if color[0] == "#" else color
    P = [s.part(m), s.ringcord(.1, .28, "rope %s" % hexa(m), twist=True)] + [s.ringcord(s.top * q, .17, "rope %s" % hexa(m), twist=True) for q in (.17, .55, .80)]
    for i in range(claws):
        a = i * 360 / claws
        c = horn([(0, 0, 0), (.9, 0, .5), (1.4, 0, 1.5), (1.1, 0, 2.7)], .46, .06, 0, trim, 14)
        P += [c.xf(s.frame(a, s.top * .60, 0)), ball(.55, "leather #4a2a18", 10, (.6, 1, 1)).xf(s.frame(a, s.top * .59, .1))]
    return P, dict(front=6.8, side=5.3, back=2.6)


also("mpu_flat kongo_chief", "mpu", flat=True, height=13.0, claws=12)


@hat("lunda cibangula")
def lunda(fit, color="cloth pat=beadwork,#e8e4d8,#1f3f8f,#a3201c,#17171c kind=linen", trim="#b0241c", seed=0, wings=3, height=13.0):
    """beaded crown of the Lunda and Chokwe chiefs: bands of glass beads, curved beaded arms at the sides, red parrot feathers"""
    h = height
    s = cap([(1.0, .2, 4), (.99, .3, 7.5, .3), (.86, .3, 10.5, .7), (.48, .1, h * .97, 1), (0, 0, h, 1)], color, fit, (6.6, 5.0, 2.0), .04, 3, seed, .5, tilt=3)
    P = [s.part(color, uv=None), s.belt(.02, 1.4, .25, color, sink=.02)]
    P += [s.ringcord(u, .20, BEAD % "#1f3f8f" if i % 2 else BEAD % "#a3201c", off=.12, twist=False) for i, u in enumerate((.05, 1.5, 6.4))]
    P += [rib(s, a, 1.6, s.top - .4, 1.1, .25, BEAD % "#17171c", .5) for a in (0, 180)]
    for sg in (1, -1):
        for i in range(wings):                                   # arms sweep out from the crown and droop
            p = s.at(sg * (64 + 30 * i), 5.2 - .4 * i, -.2)
            n = s.normal(sg * (64 + 30 * i), 5)
            X = path([p, p + n * 3.0 + (0, 0, 1.6), p + n * 6.0 + (0, 0, .8), p + n * 7.8 + (0, 0, -2.4), p + n * 7.4 + (0, 0, -5.4)], 22)
            r = np.interp(np.linspace(0, 1, 22), (0, .5, 1), (1.35, 1.1, .45))
            P.append(sweep(X, ring(14, 1), color, scale=np.stack([r, r * .8], 1), up=(0, 0, 1)))
            P += [tube(X[j] + np.array([(0, 0, 0)]) + (np.cross(unit(X[j + 1] - X[j - 1]), n)[None] * np.cos(b)[:, None] + np.cross(np.cross(unit(X[j + 1] - X[j - 1]), n), unit(X[j + 1] - X[j - 1]))[None] * np.sin(b)[:, None] * .82) * r[j] * 1.03, .15, 5, BEAD % "#a3201c" if k % 2 else BEAD % "#1f3f8f", closed=True) for b in [np.arange(16) * np.pi / 8] for k, j in enumerate((4, 9, 14, 19))]
            P.append(ball(.5, BEAD % "#e8e0d0", 10).move(X[-1]))
    P.append(plumage(s, [dict(u=s.top - 1.6, n=14, L=11, w=2.4, color=[trim, "#c8341f"], lift=.30, bend=-.15, down=0), dict(u=s.top - .6, n=8, L=13, w=2.4, color=trim, lift=.12, bend=-.1, down=0), dict(u=s.top - .1, n=4, L=17, w=3.2, color="#e8e0d0", lift=.1, down=0)], seed))
    return P, dict(front=6.8, side=5.2, back=2.4)


@hat("chokwe chibinda")
def chokwe(fit, color="cloth #5a2f1c kind=canvas", trim="brass", seed=0, lining="cotton #8a1f1a"):
    """great curled headdress of the Chokwe hunter hero: a tall front that rolls back, side pieces curling up behind the ears, brass tacks"""
    s = cap([(1.0, .2, 3.5), (.95, .3, 6.5, .4), (.70, .3, 9.8, .8), (.3, 0, 11.4, 1), (0, 0, 11.6, 1)], color, fit, (6.4, 4.8, 1.8), .06, 3, seed, .6)
    P = [s.part(mt(color, "canvas")), s.belt(.05, 1.8, .3, "leather #2a1710", sink=.02), studs(s, [(a, .95) for a in range(0, 360, 9)], .26, trim, .3)]
    n = 40
    C = path([(8.6, 0, 6.8), (10.2, 0, 11.5), (9.2, 0, 17.0), (4.6, 0, 21.6), (-2.0, 0, 22.6), (-7.0, 0, 19.4), (-8.2, 0, 14.4), (-5.2, 0, 12.0), (-2.6, 0, 14.0)], n)
    x = np.linspace(-1, 1, 17)
    w = np.interp(np.linspace(0, 1, n), (0, .18, .5, .8, 1), (5.4, 5.0, 4.2, 3.6, 3.2))
    ridge = .30 * np.abs(np.sin(x * np.pi * 3)) ** .7
    N = unit(np.cross(np.gradient(C, axis=0), (0, 1, 0)))
    G = C[:, None] + np.stack([0 * x, x, 0 * x], 1)[None] * w[:, None, None] - N[:, None] * (1.4 * x ** 2 * np.linspace(1, .3, n)[:, None] - ridge)[..., None]
    P += [slab(G, .55, mt(color, "canvas"), True), slab(G - N[:, None] * .42, .10, lining, True), tube(path(np.concatenate([G[:, 0], G[-1, 1:-1], G[::-1, -1]]), 120), .34, 7, "leather #2a1710")]
    k = np.arange(2, n - 2, 2)
    P.append(rivets(np.concatenate([G[k, j] + N[k] * .3 for j in (1, 8, 15)]), .24, trim, np.concatenate([N[k]] * 3), .6))
    for sg in (1, -1):
        C = path(np.array([(5.4, 6.4, 7.4), (3.0, 9.6, 9.0), (-1.6, 12.2, 8.6), (-6.0, 12.6, 5.0), (-7.6, 11.6, .2), (-5.6, 10.8, -3.6), (-1.8, 11.0, -3.8), (-.6, 11.6, -1.0), (-2.6, 11.8, .4)]) * (1, sg, 1), n)
        T = unit(np.gradient(C, axis=0))
        O = unit(C - (Skull.X, 0, 0) - np.stack([0 * C[:, 0], 0 * C[:, 0], C[:, 2] * .8], 1))
        S = unit(np.cross(T, O))
        O = np.cross(S, T) * 1.0
        O = O * np.sign((O * (C - (Skull.X, 0, 0))).sum(1))[:, None]
        w = np.interp(np.linspace(0, 1, n), (0, .25, .6, 1), (3.0, 4.2, 3.0, 1.3))
        G = C[:, None] + S[:, None] * (x[None, :, None] * w[:, None, None]) + O[:, None] * (ridge - 1.0 * x ** 2)[None, :, None]
        e = tube(path(np.concatenate([G[:, 0], G[-1, 1:-1], G[::-1, -1]]), 120), .30, 7, "leather #2a1710")
        P += [slab(G, .5, mt(color, "canvas"), sg > 0), e, rivets(np.concatenate([G[k, j] + O[k] * .3 for j in (1, 8, 15)]), .22, trim, np.concatenate([O[k]] * 3), .6)]
    P.append(amulet(3, 1.0).xf(s.frame(0, 3.0, .2)))
    return P, dict(front=6.6, side=4.8, back=2.0)


@hat("kongo_feathers feather_bonnet")
def kongo_feathers(fit, color="#2a1f17", trim="#a8241c", seed=0, band="cloth pat=net,#b0905a kind=linen size=.7", white="#e4dccb", big=1.0):
    """bonnet of cock, eagle and red parrot feathers (Kongo, Lunda, Luba)"""
    s = cap([(1.0, .2, 3.5), (.93, .3, 6.5, .4), (.62, .2, 9.4, .8), (.25, 0, 10.6, 1), (0, 0, 10.8, 1)], "linen #6a5230", fit, (6.6, 5.0, 2.0), .1, 3, seed, .5)
    P = [s.part("linen #6a5230"), s.belt(.05, 2.8, .3, band, sink=.03), s.ringcord(.1, .2, "rope #7a5a30", twist=True), s.ringcord(2.85, .2, "rope #7a5a30", twist=True)]
    P.append(plumage(s, [dict(u=3.0, n=26, L=11 * big, w=2.8, color=[color, "#4a3220"], tip="#17110d", lift=.42, bend=.2), dict(u=4.8, n=20, L=13 * big, w=2.8, color=[trim, "#c43a22"], lift=.34, bend=.15), dict(u=6.8, n=14, L=17 * big, w=3.8, color=[white, "#5a4430", color], tip="#2a1c14", bars="#8a7250", lift=.26, bend=.15),
                         dict(u=8.8, n=8, L=21 * big, w=4.2, color=["#4a3424", white], tip="#17110d", lift=.18, bend=.12)], seed))
    P += [cowrie(.5).xf(s.frame(a, 1.5, .4)) for a in range(-84, 85, 14)]
    return P, dict(front=6.8, side=5.2, back=2.2)


@hat("ovimbundu")
def ovimbundu(fit, color="#a8895a", trim="#1c1712", seed=0, tail=24):
    """cap of spotted cat skin with the tail hanging behind and cock feathers (Ovimbundu, Lunda hunters)"""
    s = cap([(1.0, .3, 3.5), (.95, .4, 6.5, .3), (.70, .3, 9.4, .8), (.3, 0, 10.8, 1), (0, 0, 11.0, 1)], "fur " + color, fit, (6.4, 4.8, 1.8), .14, 3, seed, .6)
    b = s.part("fur " + color)
    P = [b, coat(b, 6500, .95, color, (-1, 0, -.15), .24, seed, w=.055, tint=spots(1.9))]
    X = hang(s.at(180, 1.2, .3), tail, (-1.0, 0, .2), 18, fit, 1.2)
    P.append(boa(X, np.linspace(1.0, .55, 18), 1.3, 2600, color, False, 1.0, tint=lambda p, r: np.where((np.floor(-p[:, 2:] / 2.4) % 2) > 0, .16, 1.0) * np.ones(3), seed=seed))
    p, d = s.at(38, 7.2, .1), unit((-.55, .55, 1.0))
    P += [aim(feather(15 + 2 * (i % 3), 2.6, .42, trim, seed=i, tip="#0f3a2a" if i % 2 else None, down=0), p, d + (.12 * math.cos(i * 2.2), .12 * math.sin(i * 2.2), 0), (.4 * math.cos(i), 1, 0)) for i in range(7)] + [ball(.8, "cotton #9a1f1c", 10).move(p)]
    P += [s.cord([(q, 1.0) for q in range(0, 360, 20)], .2, "leather #3a2014", closed=True, off=.55, n=80, twist=True)] + [cowrie(.45).xf(s.frame(a, 1.0, .85)) for a in range(-60, 61, 15)]
    return P, dict(front=6.8, side=5.2, back=2.2)


@hat("ruga_ruga")
def ruga_ruga(fit, color="cotton #a3201c", trim="#3a2c20", seed=0):
    """feather crown of the East African irregulars over a red cloth, zebra mane at the back"""
    P, c = turban(fit, color, style="round", turns=4, w=4.6, t=.45, bulk="small", seed=seed, tails=((150, -4, 17, 6),))
    s = crown([(1, -.1, 4), (1, 0, 0), (1, .1, 4), (.8, 0, 7)], (7.0, 5.6, 3.2), fit, 1.5)
    P.append(plumage(s, [dict(u=1.8, n=21, a0=-125, a1=125, L=15, w=3.2, color=[trim, "#6a5038", "#d8ccb4"], tip="#17110d", bars="#8a7250", lift=.30, bend=.16, jit=.16), dict(u=2.6, n=14, a0=-110, a1=110, L=20, w=3.0, color=["#17120f", "#8a7a64"], lift=.24, bend=.25, jit=.16)], seed))
    P.append(fur_band(fit, "#e0d6c4", 2.6, (7.4, 6.0, 3.6), 2.0, .5, 2200, tint=lambda p, r: np.where(np.sin(np.arctan2(p[:, 1:2], p[:, :1]) * 22) > .1, .08, 1.0) * np.ones(3), seed=seed)[0][1])
    return P, c


@hat("straw_cloth yeke_hat")
def straw_cloth(fit, color="#cdb27c", trim="cotton #d8ccb4", R=9.0, seed=0, turn=4.5, cloth=True, height=10.0):
    """straw hat with a rolled-up brim over a hanging head cloth (Garenganze riflemen, caravan men)"""
    s = cap([(1.0, .1, height * .45, .5), (.90, .2, height * .75, .9), (.55, .1, height * .97, 1), (0, 0, height * 1.04, 1)], "basket kind=braid " + color, fit, (6.8, 5.6, 4.0), .12, 4, seed, .9, tilt=1, lining=False)
    m = "basket kind=braid " + color
    P = [s.part(m, uv="polar")]
    B, _ = brim_(s, R, lambda a, q: turn * q ** 2.6, t=.32, mat_=m, rim=.3, rim_mat="straw " + mix_(color, "#5a4020", .4), wave=.5, seed=seed)
    P += B + [s.belt(.5, 2.4, .12, "cotton #7a2a20", sink=.02)]
    if cloth:
        D = drop(lambda a: s.at(a, .1, -.35), lambda a: 15 + 3.0 * np.sin(a * RAD * 2) , 62, 298, rows=16, fit=fit, folds=13, fold=.7, flare=.10, hug=.35, gap=.7, seed=seed)
        P.append(slab(D[::-1], .14, trim))
    return P, dict(front=6.8, side=5.6 if not cloth else -2, back=4 if not cloth else -4)


@hat("dozo")
def dozo(fit, color="cloth pat=stripes,#6a3f1f:3,#5a3418:.3,#74482a:2 kind=linen", trim="leather #3a2012", seed=0):
    """hunter's cap of West Africa: brown mud-dyed cloth with two points, amulets and small horns"""
    m = mt(color, "linen")
    s = cap([(1.0, .15, 4), (.99, .2, 7.5, .2), (.88, .1, 10.5, .4), (.55, -.2, 12.0, .7), (0, 0, 12.2, 1)], m, fit, (6.2, 4.8, 2.0), .22, 3, seed, .55)
    L = (s.P - s.o) @ s.T
    up = smooth(L[..., 2], 7, 12.5) * (np.arange(len(s.P)) >= s.k)[:, None]
    L[..., 0] *= 1 - .45 * up
    L[..., 2] += up * (np.abs(L[..., 1]) / 3.6) ** 1.6 * 1.5
    s.P = L @ s.T.T + s.o
    s.measure()
    P = [s.part(m), s.belt(.05, 1.5, .14, trim, sink=.02)] + [s.cord([(a, 1.5), (a, s.top * .55), (a, s.top - .3)], .08, "cotton #d8c8a0", off=.02) for a in (0, 90, 180, 270)]
    P += talismans(s, 3.4, 11, -150, 150, (0, 3, 4, 0, 3, 5), .85, seed=seed) + talismans(s, 6.8, 5, -90, 90, (0, 4, 0), .75, seed=seed)
    return P, dict(front=6.6, side=5.2, back=2.4)


# ================================================================ America and Oceania: shared pieces
BACK = [(-12.0, 1.0), (-13.4, -5.0), (-15.6, -11.0), (-18.8, -18.0), (-21.0, -27.0), (-22.0, -38.0), (-21.8, -50.0), (-22.2, -62.0), (-24.2, -73.0), (-24.8, -84.0), (-24.6, -110.0), (-24.0, -160.0)]
SADDLE = BACK[:8] + [(-24.0, -71.0), (-28.0, -78.0), (-36.0, -82.5), (-50.0, -84.0), (-68.0, -85.0), (-84.0, -90.0), (-92.0, -102.0), (-95.0, -140.0)]


def back_line(p, L=100.0, n=40, gap=0.0, ride=False):
    """points (cm) of something that hangs from p down the back of a standing man, or (ride) of a rider and over the horse's croup"""
    q = path([p] + [(x - gap, p[1], z) for x, z in (SADDLE if ride else BACK) if z < p[2] - 2.5], 200)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    return np.stack([np.interp(np.linspace(0, min(L, s[-1]), n), s, q[:, k]) for k in range(3)], 1)


FINE = False                                                     # set by tools/u3d/real: thinner and more hairs


def fluff(p, n=60, L=4.0, color="#ebe5d8", up=(0, 0, 1), spread=.9, seed=0, w=.045):
    """soft down round a point"""
    rng = RNG(seed + 31)
    if FINE:                                                     # detailed figures: hundreds of hair-thin barbs that curl, denser and shorter towards the root
        n, w, L = n * 14, .011, L * .82
        D = np.asarray(up, float) * rng.uniform(.05, .9, (n, 1)) + unit(rng.normal(0, 1, (n, 3))) * spread
        return strands(np.asarray(p, float) + rng.normal(0, .15, (n, 3)), D, L * rng.uniform(.25, 1.0, n), unit(D + rng.normal(0, .5, (n, 3))), w, 7, .35, .16, "fur " + color, seed, root=.8, tip=1.1, turn=1.0, freq=1.1)
    D = np.asarray(up, float) * rng.uniform(.1, .8, (n, 1)) + unit(rng.normal(0, 1, (n, 3))) * spread
    return strands(np.asarray(p, float) + rng.normal(0, .18, (n, 3)), D, L * rng.uniform(.5, 1.1, n), unit(D + rng.normal(0, .5, (n, 3))), w, 4, .25, .22, "fur " + color, seed, root=.9, tip=1.1, turn=1.0, freq=.9)


def eagle(L=30.0, w=5.4, seed=0, color="#ebe5d6", tip="#2a1c14", wrap="#a3241c", hair_="#d9b650", down=44, bars=None, seg=9, bend=.10):
    """eagle's tail feather as the Plains peoples prepare it: red cloth and sinew round the quill, white down, dyed horsehair at the tip. Grows along +z, front to +x"""
    P = [feather(L, w, bend, color, tip, bars, seed, splits=2, down=0, seg=seg, point=.12, cup=.10, quill="#e2d8be")]
    if wrap:
        P.append(lathe([(.24, -1.3), (.40, -1.1), (.43, -.3), (.36, -.2), (.43, -.1), (.44, 1.5), (.36, 1.6), (.42, 1.75), (.30, 2.4)], 8, "wool " + wrap))
    if down:
        P.append(fluff((0, 0, 2.1), down, 4.4, seed=seed))
    if hair_:
        P.append(strands(np.repeat([[-bend * L, 0, L * .985]], 13, 0), RNG(seed).normal(0, .12, (13, 3)) + (-.25, 0, 1), RNG(seed + 1).uniform(4, 8, 13), (1, 0, 0), .017, 6, .75, .05, "fur " + hair_, seed, turn=1.0))
    return join(P)


def bead(r=.13, mat_="#e8e4d8"):
    return lathe([(r * .35, -r * .6), (r, 0), (r * .35, r * .75)], 6, BEAD % mat_ if mat_[0] == "#" else mat_).rot("y", 90)


def beads_at(P, N, r=.13, mat_="#e8e4d8"):
    """small glass beads at points, flat side along N"""
    b = bead(r, mat_)
    return join([b.xf(aim_m(p, n, (0, 0, 1) if abs(n[2]) < .95 else (1, 0, 0))) for p, n in zip(np.asarray(P, float), np.asarray(N, float))])


def rosette(r=2.2, colors=("#e9e4d8", "#e9e4d8", "#2a5a9a", "#e9e4d8", "#b0281e", "#e0b030"), b=.15, base="leather #b08c5c"):
    """beaded disc looking to +x; colours from the rim inwards"""
    P = [lathe([(r + .12, -.12), (r + .12, .06), (0, .10)], 22, base).rot("y", 90)]
    k = int(r / (2 * b))
    for i in range(k):
        q = r - b - i * 2 * b
        m = max(1, int(np.pi * q / b))
        a = np.arange(m) * 2 * np.pi / m
        P.append(beads_at(np.stack([0 * a + .17, np.cos(a) * q, np.sin(a) * q], 1), np.repeat([[1.0, 0, 0]], m, 0), b, colors[min(i * len(colors) // k, len(colors) - 1)]))
    return join(P)


def ermine(X, r=.75, seed=0, color="#ece6d9", tip="#17130f", n=1000):
    """white winter weasel skin with its black tail tip along points"""
    X = np.asarray(X, float)
    k = int(len(X) * .80)
    q = np.linspace(0, 1, len(X))
    return boa(X[:k + 1], (r * (1.05 - .55 * q))[:k + 1], .75, n, color, False, .75, seed=seed, lift=.45, w=.035) + lock(X[k - 1:], r * .5, 60, "fur " + tip, .04, seed, ragged=.3)


def hide(edge, L=30.0, a0=95, a1=265, color="#5a4632", hair_l=3.0, n=5000, tint=None, fit=(1, 1), flare=.10, seed=0, rows=14, folds=5, fold=.5, lift=.35, leather="leather #8a6a48", curl=.05, w=.05):
    """a skin with its hair hanging from an edge down over neck and shoulders"""
    D = drop(edge, L, a0, a1, rows, fit=fit, flare=flare, folds=folds, fold=fold, seed=seed)
    f = slab(D[::-1], .25, "fur " + color)
    return f + coat(slab(D[::-1], .25, "fur " + color), n, hair_l, color, (0, 0, -1), lift, seed, w, tint, .2, curl, 3)


def band_of(fit, color, w=2.6, band=(7.0, 5.4, 3.2), knot_=180, tails=(12, 9), seed=0, **kw):
    return headband(fit, color, w, band, .16, knot_, tails, min(3.2, w), seed=seed, **kw)


# ================================================================ North America
def horns_of(s, kind="split", color="horn #1d1713", wrap="#a3241c", hair_="#a3241c", seed=0):
    """buffalo horns on a cap: split (halved, thin, wide) or full"""
    P = []
    for sg in (1, -1):
        p = s.at(sg * 68, 5.2, -.6)
        if kind == "split":
            q = [(0, 0, 0), (.2, 4.6, .4), (.8, 8.0, 3.2), (1.4, 9.0, 8.0), (2.0, 7.6, 12.6), (2.6, 5.4, 16.0)]
            h = horn([p + np.array(v) * (1, sg, 1) for v in q], 1.75, .22, 5, color, 30, .5, .9)
        else:
            q = [(0, 0, 0), (0, 3.6, -.3), (.2, 7.0, 1.4), (.6, 8.6, 5.0), (1.2, 8.2, 8.8), (1.7, 6.8, 11.4)]
            h = horn([p + np.array(v) * (1, sg, 1) for v in q], 2.5, .3, 6, color, 30, .92, .85)
        P.append(h)
        t = unit(np.array(q[1]) * (1, sg, 1))
        P.append(tube([p - t * .2, p + t * .9], 2.0 if kind == "split" else 2.8, 14, "wool " + wrap) if wrap else None)
        if hair_:
            e = p + np.array(q[-1]) * (1, sg, 1)
            P.append(tuft(e, (.3, -.2 * sg, 1), 6.5, hair_, 90, .5, .3, .035, seed))
    return [x for x in P if x is not None]


@hat("war_bonnet")
def bonnet(fit, color="#ebe5d6", trim="cloth pat=beads kind=canvas", tip="#2a1c14", n=31, L=30.0, w=5.4, wrap="#a3241c", hair_="#d9b650", trail_=0, length=108.0, cloth="wool #8a1d1a", ride=False, drops=True, horns=None,
           base="suede #b08c5c", bars=None, sweep=0.0, seed=0, coat_=None, hide_=0.0, line=None, top_=True):
    """eagle feather bonnet of the Plains: n feathers of L cm round the head. trail_: rows of feathers (1 or 2) on a cloth strip down the back, length cm; ride: over the horse's croup; line: own points of the strip in cm.
    trim: brow band of beads, drops: ermine and ribbons at the temples, horns: 'split' or 'full', coat_: colour of fur on the cap, hide_: length of a hairy skin behind, sweep: feathers lie further back"""
    s = cap([(1.0, .15, 3.5), (.95, .25, 6.5, .4), (.68, .2, 9.6, .8), (.3, 0, 11.2, 1), (0, 0, 11.5, 1)], base, fit, (6.8, 5.2, 2.2), .12, 3, seed, .8)
    P = [s.part(base)]
    if coat_:
        flow = lambda p, N: np.stack([-1 - 0 * p[:, 0], p[:, 1] * .08, -.45 - 0 * p[:, 0]], 1)
        P.append(coat(s.part("fur " + coat_), 7000, 1.4 if horns != "full" else 3.4, coat_, flow, .45, seed, .05, None, .25, .04 if horns != "full" else .16, 3))
    if hide_:
        P.append(hide(lambda q: s.at(q, .5, .1), hide_, 82, 278, coat_ or "#3a261a", 4.0, 5200, fit=fit, seed=seed, curl=.14))
    if horns:
        P += horns_of(s, horns, wrap=wrap, hair_=hexa(cloth) if horns == "split" else None, seed=seed)
    K = [eagle(L * (1 + .035 * (i % 3 - 1)), w, seed + i, color, tip, wrap, hair_, bars=bars) for i in range(5)]

    def way(a):
        c, h = math.cos(a * RAD), (1 + math.cos(a * RAD)) / 2
        return unit([(.57 - .15 * h) * c - 1.05 + .42 * h - sweep, (.57 - .15 * h) * math.sin(a * RAD) * 1.15, .28 + .82 * h ** .8])
    lace = []
    for i, a in enumerate(np.linspace(-168, 168, n) if n else ()):
        at = lambda b, k: s.at(b, 2.7, .30) + way(b) * k
        d, T = way(a), unit(at(a + 4, L * .5) - at(a - 4, L * .5))
        F = np.cross(T, d)
        P.append(aim(K[i % 5], at(a, .6), d, F * .985 + T * .17))
        lace.append(at(a, L * .43) + F * .12 - (.10 * .43 ** 2 * L) * F)
    if n:
        P.append(tube(path(lace, n * 3), .035, 4, "rope #e4dcc8"))
    if n and top_:                                               # the long stripped quill in the middle
        P.append(aim(tube([(0, 0, 0), (0, 0, L * .45), (-1.0, 0, L * .85)], (.12, .09, .04), 5, "bone #e2d8be") + fluff((-1.0, 0, L * .85), 70, 4.5, "#f0ebe0", seed=seed), s.P[-1, 0], (-.75, 0, 1), (1, 0, 0)))
    P += [s.belt(.05, 3.2, .22, trim, sink=.02), s.ringcord(.05, .13, "wool " + wrap, off=.16), s.ringcord(3.2, .13, "wool " + wrap, off=.16)]
    for sg in (1, -1):
        if drops:
            P.append(rosette(2.0).xf(s.frame(sg * 77, 1.7, .32)))
            for j, (a, l, y) in enumerate(((70, 25, .1), (78, 30, .8), (86, 22, .2))):
                X = hang(s.at(sg * a, .4, .45), l, s.normal(sg * a, 1) * .5, 18, fit, .7 + y)
                P.append(ermine(X, .72, seed + j) if j != 1 else ribbon(X, 2.0, .06, 1, .14, X - (Skull.X, 0, 0) - np.stack([0 * X[:, 0], 0 * X[:, 0], X[:, 2]], 1), "satin " + wrap, seed))
    if trail_:
        p0 = s.at(180, 1.6, .5)
        X = np.asarray(line, float) if line is not None else back_line(p0, length, 54, 1.0, ride)
        T = unit(np.gradient(X, axis=0))
        S = np.repeat([[0, 1.0, 0]], len(X), 0)
        N = unit(np.cross(S, T))
        wd = np.interp(np.linspace(0, 1, len(X)), (0, .12, 1), (4.5, 7.6, 7.2))
        x = np.linspace(-1, 1, 9)
        G = X[:, None] + S[:, None] * (x[None, :, None] * wd[:, None, None]) - N[:, None] * ((np.abs(x) ** 2.5 * 1.1)[None, :, None])
        Q = [slab(G[:, 1:8], .28, cloth), slab(G[:, :2], .29, "wool #d8ac3c"), slab(G[:, 7:], .29, "wool #d8ac3c")]
        c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
        K2 = [eagle(L * k, w * .95, seed + 7 + i, color, tip, wrap, hair_, 26, bars, 7) for i, k in enumerate((1.0, .93, .97))]
        m = int(c[-1] / (3.3 if trail_ == 2 else 2.6))
        rng = RNG(seed + 4)
        for sg in ((1, -1) if trail_ == 2 else (0,)):
            for i in range(1, m):
                q = c[-1] * i / m
                at = lambda M: np.array([np.interp(q, c, M[:, k]) for k in range(3)])
                p, t, o, sd = at(X), unit(at(T)), unit(at(N)), at(S)
                j = rng.normal(0, .05, 3)
                if sg:
                    d = unit(o * .62 + sd * sg * .72 + t * .50 + j)
                    p, f = p + sd * sg * 5.0 + o * .1, unit(np.cross(sd * sg * .55 + o * -.6, np.cross(d, o))) * 0 - t * .55 + o * .75 - sd * sg * .55
                else:
                    e = 1 if i % 2 else -1
                    d = unit(o * .85 + t * .60 + sd * e * .20 + j)
                    p, f = p + sd * e * 1.0 + o * .1, -t * .75 + sd * e * .55
                Q.append(aim(K2[i % 3].scale(1 - .16 * i / m), p, d, f))
        P.append(trail(join(Q)))
    return P, dict(front=7.0, side=5.4, back=2.4)


also("war_bonnet_trailer", "war_bonnet", trail_=1)
also("war_bonnet_double", "war_bonnet", trail_=2)
also("war_bonnet_rider", "war_bonnet", trail_=2, ride=True, length=150)
also("horned_bonnet", "war_bonnet", n=0, horns="split", coat_="#e6dfd0", trail_=1, length=95, drops=True, cloth="wool #a3241c")
also("buffalo_horns", "war_bonnet", n=0, horns="full", coat_="#2c1d14", hide_=22.0, wrap="", drops=False, base="fur #2c1d14", trim="leather #4a2c1a")


def heru(h=6.0, w=5.4, teeth=11, mat_="walnut", eye="abalone", tooth=6.0):
    """Maori comb standing on the origin (teeth down), front to +x"""
    o = path([(-w / 2, 0), (-w / 2 - .1, h * .45), (-w * .40, h * .82), (-w * .12, h), (w * .20, h * .97), (w * .42, h * .84), (w * .40, h * .70), (w * .56, h * .62), (w * .50, h * .48), (w * .55, h * .36), (w / 2, h * .22), (w / 2, 0)], 46)
    P = [plate(np.asarray(o)[::-1], .42, mat_, bevel=.08, plane="yz")]
    x = np.linspace(-.46, .46, teeth) * w
    P += [tube([(0, q, .1), (0, q * .97, -tooth * .5), (0, q * .94, -tooth)], (.20, .17, .06), 6, mat_) for q in x]
    P += [tube([(.22, -w * .45, h * .10), (.24, 0, h * .12), (.22, w * .45, h * .10)], .09, 5, mat_), ball(.34, eye, 10, (.5, 1, 1)).move(.2, w * .34, h * .62), ball(.13, "#17120f" and "horn #17120f", 8, (.5, 1, 1)).move(.36, w * .34, h * .62)]
    P += [tube(np.c_[0 * q + .22, np.array(spiral(-w * .10, h * .55, w * .24, 1.5))[:, 0], np.array(spiral(-w * .10, h * .55, w * .24, 1.5))[:, 1]], .09, 5, mat_) for q in [np.zeros(26)]]
    return join(P)


def stripped(L=27.0, seed=0, hair_="#15110e", tail=22.0, color="#d8c9a2", curve_=.30, wrap="#9a2f28"):
    """long quill without its vane, bent forward, white down and a tress of horsehair at its end. Grows along +z, bends to +x"""
    t = np.linspace(0, 1, 14)
    S = np.stack([curve_ * L * t ** 2.4, 0 * t, L * (t - .10 * t ** 3)], 1)
    e, d_ = S[-1], unit(S[-1] - S[-2])
    P = [tube(S, np.linspace(.17, .055, 14), 7, "bone " + color)]
    if wrap:
        q = np.linspace(.0, .42, 8)
        for i in range(7):
            u = np.linspace(q[i], q[i + 1] - .004, 4)
            P.append(tube(np.stack([curve_ * L * u ** 2.4, 0 * u, L * (u - .10 * u ** 3)], 1), np.array([.19, .215, .215, .19]) * (1 - .25 * i / 7), 8, "wool " + (wrap, "#d9b04a", wrap, "#e6dcc4", wrap, "#d9b04a", "#e6dcc4")[i]))
    P.append(fluff(e - d_ * .6, 60, 3.4, seed=seed, up=d_))
    rng = RNG(seed + 3)
    n = 90
    P.append(strands(np.repeat(e[None], n, 0) + rng.normal(0, .05, (n, 3)), rng.normal(0, .07, (n, 3)) + (1.0, 0, .55), tail * rng.uniform(.7, 1.05, n), (0, 1, 0), .022, 12, 1.15, .05, "fur " + hair_, seed, turn=1.0))
    return join(P)


@hat("eagle_feather")
def hair_feathers(fit, color="#ebe5d6", trim="#2a1c14", at=((178, 66, 10, 5),), L=29.0, w=5.0, kind="eagle", wrap="#a3241c", drop_=(), band=None, band_w=2.4, band_at=(7.0, 5.4, 3.2), tails=(12, 9), knot_=None, comb_=None, off=.7, seed=0, bars=None,
                  hair_="#d9b650", bend=.10, crease=.10, band_folds=1, band_knot=180, snug=None):
    """feathers worn in the hair. at: (angle round the head, height on the skull in degrees, lean back, lean left) for each; drop_: (angle, height in cm, length): hanging tip down;
    kind: eagle, huia (black, white end), white (slender), rhea (loose grey); band: cloth or bead band, knot_: colour of a topknot with its binding, comb_: material of a Maori comb"""
    sk, P = skull(fit), []
    rng = RNG(seed)
    if band:
        P += band_of(fit, band, band_w, band_at, band_knot, tails=tails, seed=seed, crease=crease, folds=band_folds, snug=snug)[0]

    def one(l, i):
        if kind == "eagle":
            return eagle(l, w, seed + i, color, trim, wrap, hair_, bars=bars, bend=bend)
        if kind == "rhea":
            return plume(l, w, .55, 230, color, seed + i, .06)
        if kind == "quill":
            return stripped(l, seed + i, wrap=wrap)
        return feather(l, w, bend, color, trim if kind == "huia" else None, bars, seed + i, splits=2, down=.05, seg=9, point=.05 if kind == "huia" else .5) + (fluff((0, 0, 1.2), 24, 2.6, seed=seed + i) if kind == "white" else fluff((0, 0, 1.0), 14, 1.8, "#2a2622", seed=seed + i))
    e = np.array([math.cos(66 * RAD) * -1, 0, math.sin(66 * RAD)])
    if knot_:                                                    # hair drawn up and bound
        c = C0 + e * (sk.sph(e[None])[0] - .3)
        r = np.random.default_rng(3).normal(0, 1, (260, 3))
        h = unit(r) * (2.7, 2.7, 2.5) + c + e * 3.6
        P += [ball(2.7, "hair " + knot_, 20, (1, 1, .92)).move(c + e * 3.6), tube([c - e * .3, c + e * 1.6], (2.7, 2.1), 14, "hair " + knot_), rope(np.array([c + e * 1.25 + (2.15 * math.cos(q), 2.15 * math.sin(q), 0) for q in np.linspace(0, 4 * np.pi, 50)]) + np.linspace(0, .5, 50)[:, None] * e, .17, mat="rope #cbbb94"),
              strands(h, np.cross(unit(r), e) + r * .1, 3.4, unit(r), .05, 4, .1, .10, "fur " + knot_, seed, root=.6, tip=1.2)]
        off = max(off, 2.2)
    for i, (a, el, back, left) in enumerate(at):
        D = np.array([math.cos(el * RAD) * math.cos(a * RAD), math.cos(el * RAD) * math.sin(a * RAD), math.sin(el * RAD)])
        p = C0 + D * (sk.sph(D[None])[0] + off)
        d = unit((-math.tan(min(back, 85) * RAD), math.tan(np.clip(left, -85, 85) * RAD), 1))
        P.append(aim(one(L * (1 + .05 * rng.normal()), i), p, d, (1, .12 * rng.normal(), .1)))
    for i, (a, z, l) in enumerate(drop_):
        X = hang(sk.ring(np.array([a * RAD]), np.array([z]), 1.0)[0], 5.0, unit((math.cos(a * RAD), math.sin(a * RAD), 0)) * .6, 7, fit, 1.1)
        P += [tube(X, .09, 5, "leather #6a4a2c"), beads_at(X[2:6], np.repeat([[0, 0, 1.0]], 4, 0), .24, "#2a5a9a"), aim(one(l, i + 5), X[-1], (.10 * math.cos(a * RAD), .10 * math.sin(a * RAD), -1), (math.cos(a * RAD), math.sin(a * RAD), 0))]
    if comb_:
        p = C0 + e * (sk.sph(e[None])[0] + (3.6 if knot_ else .6)) + (0, 0, 1.5 if knot_ else .4)
        P.append(aim(heru(mat_=comb_), p + (-1.2, -1.0, 0), (-.30, .10, 1), (1, .1, .1)))
    if not P:
        P = [ball(.01)]
    return P, dict(front=band_at[0], side=band_at[1], back=band_at[2], band=band_w) if band else None


also("stripped_quills", "eagle_feather", kind="quill", at=((24, 60, -22, 13), (-30, 62, -12, -8)), L=27.0)
also("eagle_feathers", "eagle_feather", at=((172, 62, 16, 17), (188, 62, 12, -13)))
also("feather_slant heyoka_feather", "eagle_feather", at=((165, 72, 30, 68),), wrap="#8a1c1c")
also("feather_drop", "eagle_feather", at=(), drop_=((-112, 5.5, 25), (-122, 5.0, 21)))
also("feather_band", "eagle_feather", at=((170, 40, 14, 9), (190, 40, 10, -10)), band="cloth pat=beads kind=canvas", band_w=3.0)
also("white_feather parihaka", "eagle_feather", kind="white", color="#f0ece2", at=((160, 60, 14, 12), (176, 62, 8, 2), (190, 58, 16, -10)), L=17.0, w=3.0, wrap=None)
also("maori_feathers huia", "eagle_feather", kind="huia", color="#141110", trim="#efe9dc", at=((172, 62, 10, 12), (186, 64, 6, -6), (178, 58, 22, 3)), L=19.0, w=4.4, comb_="walnut", bend=.16)
also("maori_topknot", "maori_feathers", knot_="#1a1512", at=((172, 66, 8, 14), (186, 66, 4, -8), (178, 64, 20, 3)), comb_="bone #ddd2b8")
also("maori_white", "eagle_feather", kind="white", color="#efeadf", at=((172, 66, 10, 14), (182, 70, 4, 1), (190, 66, 8, -13)), L=26.0, w=2.6, comb_="walnut", bend=.22, wrap=None)
also("maori_band hauhau", "eagle_feather", kind="huia", color="#141110", trim="#efe9dc", at=((64, 26, 6, 10), (78, 27, 14, 16)), L=18.0, w=4.2, band="cloth pat=taniko,#17141a,#e9e2d0,#9c261c kind=linen", band_w=4.0, band_at=(6.8, 5.2, 3.0), tails=(0, 0), off=1.3)
also("mapuche_feathers", "eagle_feather", kind="rhea", color="#8d867c", at=((10, 38, 6, 6), (-8, 38, 2, -8), (22, 36, 12, 16)), L=17.0, w=5.0, band="cloth pat=stripes,#9c241c:1.2,#e8dfc8:.3,#9c241c:1.2 kind=wool", band_w=2.8, tails=(18, 15), off=1.2)


@hat("roach")
def roach(fit, color="#a3241c", trim="#a3241c", L=12.0, feathers=1, splay=1.0, n=3400, seed=0, spreader=True, tip="#2a1c14"):
    """crest of dyed deer hair (color) with long guard hairs of the porcupine (trim) from the forehead to the nape, a bone spreader and one or two eagle feathers"""
    sk, rng = skull(fit), RNG(seed + 1)
    e = np.linspace(48, 150, 60) * RAD
    D = np.stack([np.cos(e), 0 * e, np.sin(e)], 1)
    X = C0 + D * (sk.sph(D) + .45)[:, None]
    P = [ribbon(X, np.interp(np.linspace(0, 1, 60), (0, .2, .7, 1), (1.6, 3.2, 3.0, .9)), .3, 1, .02, D, "rope " + hexa(color))]
    for k, (m, l, c, sp, q) in enumerate(((n, L, trim, splay * .75, .55), (n, L * .62, color, splay * 1.35, 1.0))):
        t = rng.random(m)
        i = t * 59
        p, d = lut(np.repeat(X[:, None], 2, 1), i, 0 * i), lut(np.repeat(D[:, None], 2, 1), i, 0 * i)
        T = unit(np.stack([-d[:, 2], 0 * t, d[:, 0]], 1))
        sd = rng.uniform(-1, 1, m)
        ww = np.interp(t, (0, .2, .7, 1), (.7, 1.5, 1.4, .4)) * q
        dd = d + np.stack([0 * t, sd * sp, 0 * t], 1) + T * (.10 + .55 * (t - .35))[:, None] + rng.normal(0, .07, (m, 3))
        P.append(strands(p + np.stack([0 * t, sd * ww, 0 * t], 1), dd, l * (.62 + .42 * np.sin(np.pi * np.clip(t, 0, 1) ** .75)) * rng.uniform(.85, 1.08, m), np.stack([0 * t, np.sign(sd), 0 * t], 1), .035, 4, .10, .02, "fur " + c, seed + k, root=.55, tip=1.3, turn=.7))
    if spreader:
        k = slice(16, 34)
        P.append(ribbon(X[k] + D[k] * .75, 1.7, .22, 1, .01, D[k], "bone #d9cfb6"))
    for j in range(feathers):
        i = 20 + 9 * j
        P += [tube([X[i] + D[i] * .6, X[i] + D[i] * 4.4], .42, 8, "bone #d9cfb6"), aim(eagle(27, 4.8, seed + j, tip=tip, wrap="#e0b030"), X[i] + D[i] * 3.6, (-.42 - .1 * j, .30 - .5 * j, 1), (1, .3, .1))]
    return P, None


also("roach_dark", "roach", trim="#231a14", color="#a3241c", splay=.6)


def ringed(period=3.4, dark=.28, k=0, phase=0.0):
    """tint of a ringed tail for boa(): dark bars across"""
    return lambda p, r: np.where(np.sin((p[:, 2:3] + phase) / period * 2 * np.pi) > .1, dark, 1.0) * np.ones(3)


@hat("fur_cap")
def fur_cap(fit, color="#5a4230", trim="#3a2a1e", tail=26, rings=True, L=1.7, height=11.0, band=(5.8, 3.6, .6), brow=4.4, side=165, seed=0, n=9000, tail_r=1.7):
    """trapper's cap of fur with a turned-up band and the animal's tail behind"""
    s = cap([(1.0, .5, height * .4), (.98, .7, height * .66, .3), (.72, .5, height * .92, .8), (.3, .1, height * 1.03, 1), (0, 0, height * 1.05, 1)], "fur " + color, fit, band, .22, 3, seed, .8)
    P = [s.part("fur " + color), coat(s.part("fur " + color), n, L, color, (-1, 0, -.25), .40, seed, .05, pied(color, color, mix_(color, "#c8b490", .35), trim))]
    if brow:
        B, _ = fur_band(fit, trim, brow, band, L * .95, 1.2, 6000, pied(trim, color, trim), seed)
        P += B
    if tail:
        X = hang(s.at(side, 1.5, .8), tail, s.normal(side, 1) * 1.0, 20, fit, 1.6)
        P.append(trail(boa(X, np.interp(np.linspace(0, 1, 20), (0, .3, .85, 1), (.9, tail_r, tail_r * .85, .35)), L * 1.25, 4200, color, False, .95, seed=seed, tint=ringed() if rings else pied(color, trim))))
    return P, dict(front=band[0] + .4, side=band[1] + .3, back=band[2] + .3)


also("coonskin", "fur_cap", color="#7d6c56", trim="#5c4c3a", rings=True)
also("beaver_cap", "fur_cap", color="#4a3020", trim="#3a2518", tail=0, height=11.5)


@hat("otter_cap otter_turban")
def otter(fit, color="#3b2618", trim="#e9e4d8", w=8.2, tail=30, feathers=1, rosettes=3, seed=0, side=-118):
    """turban of otter fur of the Plains and Prairie peoples: beaded rosettes, the tail hanging at the side with a strip of beads, eagle feathers behind"""
    B, s = fur_band(fit, color, w, (6.2, 4.6, 2.2), 1.7, 1.25, 10000, pied(color, color, "#5a3c26", "#22150d"), seed)
    P = list(B)
    for a in (0, 62, -62, 124)[:rosettes]:
        P.append(rosette(2.3, ("#e9e4d8", "#2a5a9a", "#e9e4d8", "#b0281e", "#e0b030")).xf(s.frame(a, w * .52, .95)))
    if tail:
        X = hang(s.at(side, w * .4, .8), tail, s.normal(side, 2) * 1.1, 22, fit, 1.4)
        r = np.interp(np.linspace(0, 1, 22), (0, .15, 1), (2.6, 2.4, .7))
        P.append(trail(boa(X, r, 1.7, 5200, color, False, .5, unit((X - (Skull.X, 0, 0)) * (1, 1, 0)), seed=seed, tint=pied(color, "#5a3c26", "#22150d"))))
        N = unit((X - (Skull.X, 0, 0)) * (1, 1, 0))
        for j, c in enumerate((trim, "#b0281e", trim)):
            k = np.linspace(2, 15, 34)
            p = np.stack([np.interp(k, np.arange(22), X[:, q]) for q in range(3)], 1)
            m = unit(np.stack([np.interp(k, np.arange(22), N[:, q]) for q in range(3)], 1))
            S = unit(np.cross(m, np.gradient(p, axis=0)))
            P.append(trail(beads_at(p + m * 1.75 + S * (j - 1) * .34, m, .17, c)))
    for j in range(feathers):
        P.append(aim(eagle(28, 5.0, seed + j), s.at(172 + 16 * j, w * .6, -.3), (-.30, .14 - .3 * j, 1), (1, .1, .2)))
    return P, dict(front=6.6, side=5.0, back=2.6)


@hat("wolf_scout wolf_skin")
def wolf_scout(fit, color="#8a7f70", trim="#2b251f", length=62.0, seed=0, light="#c9bfae", paws=True, n=15000, ride=False):
    """wolf skin of the scouts: the scalp with ears and muzzle over the head, the pelt down the back, forelegs over the shoulders"""
    from .sdf import Sculpt
    s = Sculpt(sym=True)
    s.ell((-1.2, 0, 7.4), (12.2, 9.3, 7.9))                        # scalp
    s.ell((6.2, 0, 11.2), (5.0, 5.4, 3.6), k=2.0)                  # brow
    s.cap((8.6, 0, 11.4), (18.2, 0, 8.9), 3.3, 1.75, k=1.8, flat=((0, 1, 0), .88))
    s.ell((18.9, 0, 9.7), (1.25, 1.35, 1.05), k=.35)                # nose
    s.ell((3.5, 7.2, 8.4), (4.8, 3.2, 4.4), k=1.6)                 # cheeks
    s.cut("line", [(19.4, 0, 8.3), (17.6, 1.5, 7.9), (13.0, 2.7, 7.7), (9.4, 4.3, 8.0)], [.16, .16, .2, .1], k=.3)
    s.cut("ell", (9.6, 3.35, 11.3), (1.15, .55, .62), k=.3, R=rot("z", 32) @ rot("y", -8))   # eye slit
    s.cut("ball", (19.9, .55, 9.9), .28, k=.15)
    s.cut("ell", (-1.0, 0, 3.2), (11.0 * fit[1], 8.4 * fit[0], 10.2), k=.2)
    s.cut("box", (0, 0, -6.0), (60, 60, 11.6), k=.6, R=rot("y", -11))
    f = s.mesh(.55, lo=(-15, -12, 0), hi=(22, 12, 18), mat="fur " + color)
    nose = lambda p: np.hypot(np.hypot(p[:, 0] - 19.2, p[:, 1]), p[:, 2] - 9.7)
    muzzle = lambda p: smooth(p[:, 0], 9.0, 16.0)

    def flow(p, N):
        d = np.stack([-1.0 - 0 * p[:, 0], .35 * p[:, 1] / 6, -.10 - .06 * np.abs(p[:, 1])], 1)
        return d

    def share(p):
        eye = np.hypot(np.hypot((p[:, 0] - 9.8) / 1.5, (np.abs(p[:, 1]) - 3.4) / 1.2), (p[:, 2] - 11.3) / .9)
        return np.clip((.16 + .84 * (1 - muzzle(p))) * (nose(p) > 1.7) * (eye > 1.0) * (np.hypot((p[:, 0] + 1) / 11.4, p[:, 1] / 8.8) > .0) * (p[:, 2] > 4.0 + .1 * p[:, 0] * 0), 0, 1)

    def tint(p, rng):
        k = np.clip(np.abs(p[:, 1]) / 8, 0, 1) * smooth(p[:, 2], 12.5, 7.5) + .8 * smooth(p[:, 0], 12, 17) * smooth(np.abs(p[:, 1]), .6, 1.8)
        c0, c1, c2 = (np.array(mat.rgb(x)) for x in (color, light, trim))
        dk = np.exp(-(p[:, 1] / 2.2) ** 2) * smooth(p[:, 2], 9, 13) * .75
        r = rng.random(len(p))
        c = c0 + (c1 - c0) * np.clip(k + .35 * (r > .8), 0, 1)[:, None]
        return (c + (c2 - c) * np.clip(dk + .7 * (r < .16), 0, 1)[:, None]) / c0
    P = [f, coat(f, n, 3.2, color, flow, .42, seed, .05, tint, .2, .05, 3, share=share)]
    P += [ball(1.12, "leather #17120f rough=.35", 16, (1.0, 1.12, .82)).move(19.0, 0, 9.75)]
    for sg in (1, -1):                                          # ears
        o, z = np.array([2.6, sg * 5.0, 13.2]), unit((-.10, sg * .32, 1))
        q = np.linspace(0, 1, 9)
        b = np.linspace(-118, 118, 13) * RAD
        E = np.stack([np.stack([-np.cos(b) * 1.7 * (1 - t) ** .75 * 1.0, np.sin(b) * 2.7 * (1 - t) ** .62, 0 * b + 6.8 * t], 1) for t in q])
        e = slab(E, .28, "fur " + color)
        e = e + coat(e, 1300, 1.0, mix_(color, trim, .35), (0, 0, 1), .25, seed, .04, seg=2) + strands(np.stack([0 * q[1:7] - .6, 0 * q[1:7], q[1:7] * 4], 1).repeat(14, 0) + RNG(1).normal(0, .5, (84, 3)), RNG(2).normal(0, .3, (84, 3)) + (.3, 0, 1), 2.4, (1, 0, 0), .05, 3, .2, .05, "fur " + light, seed)
        P.append(aim(e, o, z, (1, sg * .45, 0)))
    H = lambda a: np.array([Skull.X, 0, 0]) + np.stack([12.4 * fit[1] * np.cos(a * RAD), 9.6 * fit[0] * np.sin(a * RAD), 0 * a + 5.0 - 2.2 * (1 - np.cos((a - 90) * RAD)) * (np.abs(a - 180) < 90) * 0], 1)
    X = back_line((-11.6, 0, 6.0), length, 30, .6, ride)          # the pelt on the back
    t = np.linspace(0, 1, 30)
    wd = np.interp(t, (0, .10, .24, .5, .8, 1), (9.6, 10.5, 17.0, 15.0, 13.5, 8.0))
    x = np.linspace(-1, 1, 19)
    wrap_ = np.interp(t, (0, .10, .24, .5, 1), (13.5, 11.0, 8.0, 5.0, 3.5))
    G = X[:, None] + np.stack([wrap_[:, None] * np.abs(x) ** 2.2, x * wd[:, None] * (1 - .10 * np.abs(x) ** 3 * (t[:, None] < .15)), -1.5 * np.abs(x) ** 2 * smooth(t, .1, .3)[:, None] + .8 * noise(np.stack([x * 4 + 0 * t[:, None], t[:, None] * 9 + 0 * x], -1), 1.7, seed)], -1)
    g = slab(G, .3, "leather #a08262", True)
    g1 = slab(G, .3, "fur " + color, True)
    N = -np.ones(3)

    def tint2(p, rng):
        c0, c1, c2 = (np.array(mat.rgb(x)) for x in (color, light, trim))
        r = rng.random(len(p))
        c = c0 + (c1 - c0) * np.clip(smooth(np.abs(p[:, 1]), 6, 15) * .8 + .3 * (r > .8), 0, 1)[:, None]
        return (c + (c2 - c) * np.clip(.65 * np.exp(-(p[:, 1] / 4.5) ** 2) + .8 * (r < .2), 0, 1)[:, None]) / c0
    Q = [g1, coat(slab(G - (.05, 0, 0), .02, "fur " + color, True), n, 4.6, color, (0, 0, -1), .38, seed + 1, .055, tint2, .25, .06, 3)]
    T = hang(G[-1, 9], 27, (-.6, 0, -1), 14, fit, .5) if not ride else None
    if T is not None:
        Q.append(boa(T, np.interp(np.linspace(0, 1, 14), (0, .5, 1), (1.5, 2.4, .5)), 3.6, 3600, color, False, .9, seed=seed, tint=pied(color, trim, light), lift=.55))
    if paws:
        for sg in (1, -1):
            L_ = path([(-9.5, sg * 12.5, -13.0), (-3.0, sg * 13.6, -15.5), (4.5, sg * 11.6, -18.0), (9.6, sg * 9.4, -25.0), (11.6, sg * 8.6, -36.0), (12.4, sg * 8.4, -46.0)], 22)
            Q += [boa(L_, np.interp(np.linspace(0, 1, 22), (0, .5, .9, 1), (2.6, 1.7, 1.5, 1.0)), 1.6, 3000, color, False, .55, unit((L_ - (0, 0, 0)) * (1, 1, 0) + (.2, 0, .3)), seed=seed, tint=pied(color, light, light, trim))]
            Q += [horn([L_[-1] + (.2, k * .5, -.2), L_[-1] + (.9, k * .6, -1.2), L_[-1] + (.7, k * .6, -2.0)], .2, .04, 0, "horn #1c1713", 7) for k in (-1.4, -.5, .5, 1.4)]
    P.append(trail(join(Q)))
    return P, dict(front=5.0, side=3.0, back=0.0)


# ================================================================ South America
@hat("chullo")
def chullo(fit, color="cloth pat=knit,#8a1f24,#e9dcc0,#e0a030,#1f5a4a kind=wool", trim="#e0a030", height=17.0, flaps=11.5, seed=0, tassels=True, lean=(-2.2, 0.0)):
    """knitted cap of the Andes with ear flaps and tassels; its soft point falls back"""
    s = cap([(1.0, .30, 4), (.97, .38, 7.5, .3), (.74, .32, 11.2, .7, lean[0] * .2), (.40, .2, 14.2, 1, lean[0] * .6), (.12, .1, height, 1, lean[0]), (0, 0, height + .3, 1, lean[0])], color, fit, (6.2, 4.2, 1.4), .26, 3.0, seed, .5)
    P = [s.part(color), s.belt(-.05, 1.0, .12, "wool " + hexa(color), sink=.02)]
    red, y = hexa(color), hexa(trim)
    for sg in (1, -1):
        lo, hi = sorted((sg * 55, sg * 121))
        D = drop(lambda q: s.at(q, .5, -.05), lambda q: .6 + flaps * np.clip(1 - np.abs((np.abs(q) - 88) / 33.5) ** 1.7, 0, 1), lo, hi, rows=12, n=22, fit=fit, folds=0, fold=0, hug=.55, gap=.45, flare=.02)
        P.append(slab(D[::-1], .32, color))
        e = path(np.concatenate([D[0, :1], D[-1], D[0, -1:]]), 60)
        P.append(rope(e, .22, 3, 26, mat="wool " + y))
        if tassels:
            k = D[-1, D.shape[1] // 2]
            X = hang(k, 15, (0, 0, -1), 12, fit, .9)
            P += [rope(X, .24, 3, 9, mat="wool " + red), tassel(5.5, .55, y, "wool", 70, seed=seed).move(*X[-1])]
    if tassels:
        t = s.P[-1, 0]
        P += [tuft(t + (0, 0, -.2), (-.4, 0, 1), 4.2, y, 170, 1.0, .25, .05, seed), ball(.55, "wool " + red, 10).move(t)]
    return P, dict(front=6.4, side=1.0, back=1.6)


CROWNS = dict(
    round=lambda h: [(1.0, .10, h * .42, .15), (.95, .15, h * .70, .45), (.66, .12, h * .94, .85), (.28, 0, h * 1.03, 1), (0, 0, h * 1.04, 1)],
    flat=lambda h: [(1.0, .04, h * .5, .15), (.975, .02, h * .90, .3), (.955, 0, h, .35), (.955, 0, h, .35), (.5, 0, h * 1.01, .7), (0, 0, h * 1.01, 1)],
    pinch=lambda h: [(1.0, .05, h * .45, .15), (.93, .05, h * .80, .4), (.74, .05, h * 1.0, .7), (.36, 0, h * 1.05, 1), (0, 0, h * 1.06, 1)],
    cone=lambda h: [(1.0, .05, h * .30, .2), (.86, .05, h * .68, .5), (.70, .05, h * .94, .8), (.40, 0, h * 1.04, 1), (0, 0, h * 1.06, 1)],
    low=lambda h: [(1.0, .15, h * .5, .2), (.82, .15, h * .88, .6), (.4, 0, h * 1.02, 1), (0, 0, h * 1.03, 1)])


@hat("gaucho_hat")
def brimhat(fit, color="felt #1c1816", trim="silk #14110f", crown_="round", height=10.0, W=7.6, rise=3.0, side=0.0, front=0.0, power=1.7, band_w=2.0, edge=0.0, scarf=None, chin_="leather #2a1a10", wave=.5, crumple=.22, dent=0.0,
            fold_up=None, under=None, fringe_=None, stitch=None, seed=0, tilt=1.5, tie=0, knot_=True):
    """hats with a brim of South America. crown_: round flat pinch cone low; W: width of the brim, rise: how far its rim turns up all round, side, front: more of it at the sides / in front and behind;
    fold_up=(angle, amount): one side turned up; edge: cord round the rim (cm), scarf: cloth tied over the head under the hat, chin_: strap (tie: with hanging ends), dent: hollow along the top, fringe_: colour of wool threads round the rim"""
    m = mt(color, "felt")
    straw = m.split()[0] in ("basket", "straw")
    s = cap(CROWNS[crown_](height), m, fit, (6.9, 5.6, 4.0), crumple, 4.5, seed, .95, tilt=tilt, lining=False)
    if dent:
        def hollow(P, A, U):
            L = (P - s.o) @ s.T
            return -dent * np.exp(-(L[..., 1] / 1.7) ** 2) * smooth(U, height * .85, height * 1.2) - dent * .55 * np.exp(-((np.abs((A + 180) % 360 - 180) - 38) / 15) ** 2) * smooth(U, height * .45, height * .85) * (1 - smooth(U, height * 1.0, height * 1.25))
        s = s.push(hollow)
    P = [s.part(m, uv="polar" if straw else None)]
    f = lambda a: np.exp(-(((np.asarray(a) - fold_up[0] + 180) % 360 - 180) / 58) ** 2) * fold_up[1] if fold_up else 0 * np.asarray(a, float)
    up = lambda a, q: rise * q ** power + (side * np.sin(a * RAD) ** 2 + front * np.cos(a * RAD) ** 2) * q ** 2.3 + f(a) * W * 1.05 * q ** 1.3
    B, G = brim_(s, lambda a: W * (1 - .62 * f(a)), up, t=.34 if not straw else .28, mat_=m, under=under, rim=edge, rim_mat=(("straw " + mix_(hexa(m), "#5a4020", .35)) if straw else None) if not fringe_ else "gold", wave=wave, seed=seed)
    P += B
    if band_w:
        t = mt(trim, "silk")
        P += [s.belt(.15, .15 + band_w, .10, t, sink=.02)]
        if knot_:
            P.append(box(.34, 1.0, band_w * .92, t, .1).xf(s.frame(84, .15 + band_w / 2, .16)))
    if stitch:
        P += [tube(G[k][:-1] + s.axis * .17, .045, 4, stitch, closed=True) for k in (-2, -3)]
    if fringe_:
        for i, c in enumerate(fringe_ if isinstance(fringe_, (list, tuple)) else [fringe_]):
            P.append(fringe(G[-1], 700, 2.8, "fur " + c, .06, (0, 0, -1), seed + i, tuft=84))
    c = dict(front=6.9, side=5.7, back=4.1)
    if scarf:
        q, c, _ = kerchief(fit, scarf, (6.4, 3.2, -.8), "back", seed, .12, 9, .5, roll=.35, size=1.2)
        P += q
    if chin_:
        P.append(chin((82, 5.2), w=.9 if not tie else 0, r=.10 if not tie else .13, mat=chin_, fit=fit, tie=tie, under=(6.6, -10.7)))
    return P, c


STRAW = "basket kind=braid #d6bb80"
also("gaucho_scarf", "gaucho_hat", scarf="cotton #8f1d1c")
also("panza_burro", "gaucho_hat", color="felt #8d8072", crown_="round", height=9.5, W=6.8, rise=1.6, crumple=.45, wave=1.1, trim="wool #3a2c22", band_w=1.0)
also("llanero_hat", "gaucho_hat", color="felt #b39768", trim="leather #3a2414", crown_="pinch", height=11.0, W=9.6, rise=1.4, side=1.8, dent=1.0, band_w=1.5, wave=.4, chin_="leather #3a2414")
also("llanero_straw", "gaucho_hat", color=STRAW, trim="cotton #2a2622", crown_="round", height=10.5, W=9.4, rise=1.6, side=1.2, band_w=1.8, wave=.9, edge=.16, chin_=None)
also("jipijapa straw_hat", "gaucho_hat", color="basket kind=twill #e0cfa2 size=.5", trim="silk #1a1715", crown_="pinch", height=11.0, W=7.4, rise=1.1, dent=1.1, band_w=2.8, wave=.5, chin_=None)
also("corrosca", "gaucho_hat", color="basket kind=braid #cdb27a", trim="cotton #1f1b18", crown_="cone", height=11.5, W=8.4, rise=.4, side=.8, band_w=2.2, wave=1.0, edge=.18, chin_=None)
also("chupalla", "gaucho_hat", color="basket kind=braid #dcc48c", trim="silk #15120f", crown_="flat", height=8.6, W=9.6, rise=.3, wave=.25, crumple=.08, band_w=2.8, edge=.15, chin_="leather #1f150f")
also("huaso_hat", "gaucho_hat", color="felt #17151a", trim="silk #0f0d10", crown_="flat", height=9.0, W=9.4, rise=.3, wave=.2, crumple=.07, band_w=2.2)
also("andean_hat", "gaucho_hat", color="felt #8c7b64", trim="wool #7a1f1f", crown_="round", height=10.5, W=6.2, rise=.7, wave=1.3, crumple=.45, band_w=1.3, chin_=None)
also("montonero_hat", "gaucho_hat", color="felt #cdbf9e", trim="cotton #8f1d1c", crown_="cone", height=13.0, W=8.2, rise=1.4, side=1.4, wave=.9, crumple=.35, band_w=1.8, tie=9, chin_="cotton #8f1d1c")
also("bandeirante_hat", "gaucho_hat", color="felt #5d4431", trim="leather #2f1d12", crown_="round", height=11.5, W=12.5, rise=2.0, side=1.0, fold_up=(-72, .8), wave=1.2, crumple=.4, band_w=1.8, chin_=None)
also("jagunco vaqueiro", "gaucho_hat", color="leather #9a6236 wear=.5", trim="leather #5a3418", crown_="round", height=9.2, W=5.0, rise=1.7, wave=.35, crumple=.12, band_w=1.0, stitch="rope #d8c090", chin_="leather #5a3418", tie=0, edge=.13, knot_=False)
also("montera", "gaucho_hat", color="velvet #15131a", trim="gold", crown_="low", height=7.6, W=9.6, rise=2.4, power=2.2, wave=.3, crumple=.1, band_w=.7, under="wool #9c1f1c", edge=.22, fringe_=("#a3241c", "#d8a030"), chin_=None, knot_=False)


@hat("cangaceiro")
def cangaceiro(fit, color="leather #7a4c2a wear=.5", trim="gold", seed=0, stars=3):
    """leather hat of the bandits of the Sertao: the brim turned up in front and behind into two half moons, with stars and coins"""
    s = cap(CROWNS["round"](9.0), color, fit, (6.6, 5.2, 3.4), .10, 4, seed, .8, lining=False)
    h = lambda a: 4.0 + 9.4 * np.cos(np.asarray(a) * RAD) ** 2
    w = lambda a: 1.0 + 7.0 * np.sin(np.asarray(a) * RAD) ** 4
    P = [s.part(color)]
    B = cuff(s, h, w, .25, .42, color, curve=.5)
    P += [B, tube(B.grid[-1][:-1], .26, 7, "leather #4a2a16", closed=True)] + [tube((B.grid[k] * .5 + B.grid[k + 1] * .5)[:-1] + unit((B.grid[k] - s.o) * (1, 1, 0))[:-1] * .22, .05, 4, "rope #d8c090", closed=True) for k in (5, 6)]
    g = B.grid
    n = g.shape[1] - 1

    def spot(a, k):
        i = int(round(a % 360 / 360 * n)) % n
        p, o, t = g[k, i], unit((g[k, i] - s.o) * (1, 1, 0)), unit(g[k + 1, i] - g[k - 1, i])
        o = unit(o - t * (o @ t))
        return aim_m(p + o * .24, o, t)
    P += [plate_badge("sun", 2.1, trim).xf(spot(a, 5)) for a in (-22, 0, 22)[:stars] if True] + [plate_badge("star", 1.0, trim).xf(spot(a, 3)) for a in (-34, -11, 11, 34)]
    P += [lathe([(.85, 0), (.85, .10), (.7, .13), (.65, .08), (0, .10)], 16, trim).rot("y", 90).xf(s.frame(a, .55, .45)) for a in range(-66, 67, 12)]
    P += [s.belt(-.2, 1.4, .35, "leather #4a2a16", sink=.02), chin((84, 4.6), w=1.4, r=.12, mat="leather #4a2a16", fit=fit)]
    return P, dict(front=6.7, side=5.4, back=3.5)


def braided(s, us, colors, r=.42, off=.25):
    """bands of plaited wool one above the other round the head"""
    return [s.ringcord(u, r, "wool " + colors[i % len(colors)], off=off, twist=True) for i, u in enumerate(us)]


@hat("inca_crown llautu")
def inca_crown(fit, color="#9c1f1c", trim="gold", feathers=3, fringe_=True, plate_=True, seed=0, pompon=False, braid_=("#9c1f1c", "#d8a030", "#1f5a4a", "#9c1f1c")):
    """head band of the Inca nobles: a plait wound round the head, the red fringe with gold tubes over the brow, a gold plate and upright feathers. pompon: ball of white feathers instead (runners)"""
    s = crown([(1, -.1, 5), (1, 0, 0), (1, .1, 5)], (6.6, 5.2, 3.2), fit, .55, relax=30)
    P = braided(s, (.4, 1.15, 1.9, 2.65), braid_)
    if fringe_:
        for a in np.linspace(-34, 34, 15):
            p = s.at(a, .5, .75)
            P += [tube([p, p - (0, 0, 1.5)], .22, 8, trim), fringe(np.array([p - (0, .25, 1.4), p - (0, -.25, 1.4)]), 26, 3.6, "wool " + color, .05, (0, 0, -1), seed)]
        P.append(s.cord([(q, .6) for q in np.linspace(-38, 38, 9)], .20, "wool " + color, off=.75))
    if plate_:
        P += [plate_badge("sun", 2.5, trim).xf(s.frame(0, 3.6, .55))]
    for i in range(feathers):
        q = i - (feathers - 1) / 2
        P.append(aim(feather(16, 3.0, .10, "#16130f", tip="#efe9dc", seed=seed + i, splits=1, down=.04, point=.1, seg=9), s.at(q * 9, 3.6, .3), (-.12, q * .30, 1), (1, q * .3, 0)))
    if pompon:
        c = s.at(180, 4.6, .2) + (1.5, 0, 3.5)
        q = np.arange(130) + .5
        z = 1 - 1.7 * q / 130
        D = np.stack([np.sqrt(1 - z * z) * np.cos(q * 2.39996), np.sqrt(1 - z * z) * np.sin(q * 2.39996), z], 1)
        F = [feather(6.2 + .6 * i, 2.2, .3, "#eee8da", seed=i, splits=1, down=0, seg=6, point=0, quill="#e8dfc8") for i in range(3)]
        P += [aim(F[i % 3], c + d * .8, d, np.cross(d, (math.sin(i), math.cos(i), .3))) for i, d in enumerate(D)] + [ball(1.4, "wool " + color, 12).move(c), tube([s.at(180, 1.5, .4), c], .5, 8, "wool " + color)]
    return P, None


also("chasqui", "inca_crown", feathers=0, fringe_=False, plate_=False, pompon=True)


@hat("inca_helmet")
def inca_helmet(fit, color="cloth pat=tocapu,#9c2a1c,#e6d6ae,#1b1a20,#d59a2c kind=wool size=.8", trim="gold", crest="#a3241c", crest2="#e9e2d0", seed=0, neck=9.0):
    """helmet of the Inca soldiers: hard woven cap covered with chequered cloth, a gold crescent on the brow, a crest of feathers from ear to ear, a fringe and a neck cloth"""
    s = cap([(1.0, .35, 4), (.98, .5, 7.5, .3), (.80, .45, 11.0, .7), (.45, .2, 13.2, 1), (0, 0, 13.8, 1)], color, fit, (5.8, 4.2, 1.2), .08, 3, seed, .8)
    P = [s.part(color), s.belt(-.05, 1.6, .28, "wool #1b1a20", sink=.02)] + [s.ringcord(u, .2, "wool " + c, off=.3, twist=True) for u, c in ((.1, "#d59a2c"), (1.6, "#9c2a1c"))]
    q = np.linspace(-150, 150, 30) * RAD
    o = np.concatenate([np.stack([np.sin(q) * 5.4, -np.cos(q) * 5.4], 1), np.stack([np.sin(q) * 4.2, -np.cos(q) * 4.2 + 1.5], 1)[::-1]]) * (1, .62)
    k = plate(o, .16, trim, bevel=.05, plane="yz")
    fr = s.frame(0, 4.6, .32)
    k.v[:, 0] -= .055 * k.v[:, 1] ** 2
    P.append(k.xf(fr))
    a = np.arange(-4, 5) * 9
    P += [plate_badge("disc", .55, trim).xf(s.frame(x, .8, .3)) for x in range(-90, 91, 15)]
    t = np.linspace(-78, 78, 46)
    for r_, (L, c, w, x0) in enumerate(((13.5, crest, 2.2, -.7), (9.5, crest2, 2.0, .5), (13.0, crest, 2.2, -1.6))):
        F = [feather(L * (1 + .06 * i), w, .12, (c, mix_(c, "#17120f", .18), c)[i], seed=seed + i + 5 * r_, splits=1, down=0, seg=7, point=.05) for i in range(3)]
        for i, b in enumerate(t):
            d = np.array([-.06 - .10 * r_ * (r_ == 2) + .14 * (r_ == 1), math.sin(b * RAD), math.cos(b * RAD)])
            p = s.P[-1, 0] + s.axis * -5.2 + np.array([x0, math.sin(b * RAD) * 8.6 * fit[0], math.cos(b * RAD) * 5.2])
            P.append(aim(F[i % 3], p, d, (1, 0, 0)))
    q = s.at(np.where(t > 0, 90, 270) + 0 * t, s.top * (1 - np.abs(t) / 78 * .85), .35)
    P.append(tube(path(q[::3], 50), .55, 8, "wool #1b1a20"))
    if neck:
        D = drop(lambda b: s.at(b, .2, .1), neck, 92, 268, rows=10, fit=fit, folds=9, fold=.35, flare=.05, seed=seed)
        P += [slab(D[::-1], .2, color), fringe(D[-1], 380, 2.4, "wool #9c2a1c", .05, seed=seed, tuft=40)]
    P.append(chin((84, 3.6), r=.16, mat="wool #9c2a1c", fit=fit, tie=6, twist=True))
    return P, dict(front=6.0, side=4.4, back=0)


@hat("feather_crown tupi")
def feather_crown(fit, color="#a8201a", trim="#d9a21f", third="#27508c", L=14.0, n=30, seed=0, back=True, band="cloth pat=steps,#e4d7b4,#8a2018,#1b1a20 kind=cotton size=.7"):
    """upright crown of macaw and parrot feathers on a cotton band (Tupi, Amazon, also Inca nobles)"""
    P, s = band_of(fit, band, 2.8, (6.8, 5.2, 3.2), None if not back else 180, (16, 13), seed=seed)
    P.append(plumage(s, [dict(u=1.7, n=int(n * .9), L=L * 1.3, w=2.8, color=[color, mix_(color, "#e0501a", .35), color], lift=.17, bend=.14, jit=.05, down=0, point=.35), dict(u=1.7, n=n, L=L * .92, w=2.6, color=[third, mix_(third, "#1f7a4a", .55), third], lift=.23, bend=.13, jit=.05, down=0, point=.2),
                         dict(u=1.5, n=int(n * 1.3), L=L * .55, w=2.1, color=[trim, "#e6b83a"], lift=.29, bend=.14, jit=.05, down=0, point=0), dict(u=1.3, n=int(n * 1.7), L=L * .24, w=1.7, color=["#efe8d8"], lift=.38, bend=.2, jit=.05, down=0, point=0)], seed))
    return P, None


@hat("tlaxcala aztaxelli")
def tlaxcala(fit, color="#a3241c", trim="#ece4d2", seed=0, plumes=("#ece6d8", "#1f6a3a")):
    """twisted red and white band of the Tlaxcalan warriors with heron and quetzal feathers behind"""
    s = crown([(1, -.1, 5), (1, 0, 0), (1, .1, 5)], (6.8, 5.2, 3.0), fit, .7, relax=30)
    a = np.arange(0, 361, 3)
    P = []
    for k, c in enumerate((color, trim)):
        ph = a * RAD * 13 + k * np.pi
        P.append(tube(np.array([s.at(q, 1.2 + .72 * math.sin(p), .85 + .62 * math.cos(p)) for q, p in zip(a, ph)])[:-1], .80, 9, "cotton " + c, closed=True))
    o = s.at(180, 3.4, .2)
    P.append(knot(s.at(180, 1.2, 1.4), (-1, 0, .1), 1.5, ((.5, 13, 3), (-.5, 10, 3)), "cotton " + color, fit, seed))
    for i, q in enumerate(np.linspace(-46, 46, 9)):
        P.append(aim(feather(24 + 3 * math.cos(q * RAD * 2), 3.4, .16, plumes[0], seed=seed + i, splits=2, down=.05), o + (0, math.sin(q * RAD) * 2, 0), (-.35, math.sin(q * RAD), .35 + math.cos(q * RAD)), (1, 0, .3)))
    for i, q in enumerate(np.linspace(-34, 34, 8)):
        P.append(aim(feather(36, 1.8, .42, plumes[1], seed=seed + 20 + i, splits=1, down=0, point=1), o + (-.6, math.sin(q * RAD) * 1.6, 0), (-.40, math.sin(q * RAD), .4 + math.cos(q * RAD)), (1, 0, .3)))
    return P, None


# ---------------------------------------------------------------- Mapuche
@hat("mapuche_band")
def mapuche_band(fit, color="cloth pat=steps,#9c241c,#e6dcc2,#1b181c kind=wool size=.62", trim=None, w=3.0, tails=(20, 16), seed=0, knot_=168, band=(7.0, 5.4, 3.2)):
    """woven head band of the Mapuche (trarilonko), tied behind"""
    P, s = headband(fit, color, w, band, .22, knot_, tails, w * 1.1, seed=seed, crease=.05)
    for sg in (1, -1):
        P.append(s.cord([(q, .1 if sg > 0 else w - .1) for q in range(0, 360, 20)], .12, "wool " + hexa(color), closed=True, off=.18, n=90))
    return P, None


also("mapuche_red", "mapuche_band", color="cotton #9c1f1c", w=3.4)


@hat("trarilonko")
def trarilonko(fit, color="wool #1c1a20", trim="silver rough=.42", n=24, r=1.05, seed=0, coins=True):
    """silver head band of the Mapuche lonkos: a chain of plates on a woollen band with discs hanging from it"""
    P, s = headband(fit, color, 1.6, (7.0, 5.6, 3.6), .16, 172, (14, 11), 2.4, seed=seed, knot_size=1.0)
    A = np.arange(-n // 2 + 1, n // 2) * 330 / n
    for i, a in enumerate(A):
        m = s.frame(a, .8, .24)
        P.append(box(.16, 1.15, 1.25, trim, .05).xf(m))
        P.append(plate_badge("disc", .40, trim).xf(s.frame(a, .8, .32)))
        P += [torus_ring(.24, .055, trim).xf(s.frame(a + 165 / n, .8, .30))]
        if coins:
            p = s.at(a, .15, .30)
            q = p + unit((p - (Skull.X, 0, 0)) * (1, 1, 0)) * .12 - np.array([0, 0, .42 + r])
            P += [torus_ring(.20, .05, trim).rot("z", 90).xf(aim_m(p - (0, 0, .15), s.normal(a, .3))), lathe([(r, -.05), (r, .05), (r * .86, .10), (r * .82, .05), (r * .3, .06), (0, .14)], 18, trim).rot("y", 90).xf(aim_m(q, unit((p - (Skull.X, 0, 0)) * (1, 1, 0)) + (0, 0, -.12)))]
    return P, None


def torus_ring(r=.3, w=.06, mat_="silver"):
    """a wire ring standing upright, looking to +x"""
    a = np.arange(12) * np.pi / 6
    return tube(np.stack([0 * a, np.cos(a) * r, np.sin(a) * r], 1), w, 5, mat_, closed=True)


@hat("mapuche_helmet hide_helmet")
def mapuche_helmet(fit, color="#8a6238", trim="#9c2a1c", stripe="#d8b04a", plume_="#a3241c", seed=0, cheeks=True):
    """helmet of hardened bull hide, sewn from two halves with thong, painted bands, cheek flaps and a tuft of rhea feathers"""
    m = "leather %s wear=.5 rough=.5" % hexa(color)
    s = cap([(1.0, .4, 3.5), (.99, .55, 7.0, .3), (.80, .5, 10.8, .7), (.42, .2, 13.0, 1), (0, 0, 13.6, 1)], m, fit, (5.6, 3.8, .6), .20, 4, seed, .9)
    s = s.push(lambda P, A, U: .55 * np.exp(-(((P - s.o) @ s.T)[..., 1] / .9) ** 2) * smooth(U, 1, 3))
    P = [s.part(m), s.belt(-.05, 1.3, .3, m, sink=.03), s.belt(1.9, 4.4, .06, "paint %s wear=.6" % trim, sink=.02), s.belt(5.2, 6.4, .06, "paint %s wear=.6" % stripe, sink=.02)]
    top_ = s.top
    line = [(0, u) for u in np.linspace(.4, top_ - .3, 9)], [(180, u) for u in np.linspace(.4, top_ - .3, 9)]
    for l in line:
        X = s.path(l, 40, .12)
        for sg in (1, -1):
            P.append(tube(X + (0, sg * .55, -.05), .10, 5, "rope #d8c49a"))
        P += [tube([X[i] + (0, -.6, 0), X[i] + s.normal(l[0][0], 3) * .10, X[i] + (0, .6, 0)], .07, 5, "rope #d8c49a") for i in range(1, 39, 3)]
    if cheeks:
        for sg in (1, -1):
            D = drop(lambda q: s.at(q, .4, .15), lambda q: 10.5 - .022 * np.abs(np.abs(q) - 82) ** 1.7, *sorted((sg * 56, sg * 112)), rows=9, n=14, fit=fit, folds=0, fold=0, hug=.5, gap=.7)
            P += [slab(D[::-1], .42, m), rope(path(np.concatenate([D[0, :1], D[-1], D[0, -1:]]), 50), .13, 2, 20, mat="rope #d8c49a")]
        P.append(chin((82, -2.4), r=.13, mat="leather #4a2c18", fit=fit, tie=5, mid=[(70, -5.6), (50, -8.0), (30, -9.4)]))
    if plume_:
        t = s.P[-1, 0]
        P += [lathe([(.9, -.3), (.8, .3), (.5, .7), (.55, 1.6), (0, 1.7)], 12, "leather #4a2c18").move(*t)]
        P += [aim(plume(14 + i % 3, 7.5, .62, 260, (plume_, "#e9e2d2", "#8d867c")[i % 3], seed=i, r=.06), t + (0, 0, 1.0), (.42 * math.cos(i * 1.047) - .1, .42 * math.sin(i * 1.047), 1.6), (math.cos(i * 1.047), math.sin(i * 1.047), 0)) for i in range(6)]
    return P, dict(front=5.8, side=1.0, back=.8)


# ================================================================ Northwest Coast of America
def ovoid(x, y, w, h, turn=0.0, n=44):
    """the ovoid of formline painting: rounded box with a hollow underside"""
    a = np.arange(n) * 2 * np.pi / n
    u, v = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .60 * w / 2, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75 * h / 2
    v = np.where(v < 0, v * .80 + .13 * h * (1 - (2 * u / w) ** 2) * (v < -.2 * h), v)
    k, s = math.cos(turn * RAD), math.sin(turn * RAD)
    return np.stack([x + u * k - v * s, y + u * s + v * k], 1)


def uform(x, y, w, h, turn=0.0, n=14):
    """U shape of formline painting: base at (x, y), round end h further up"""
    a = np.linspace(0, np.pi, n)
    q = np.concatenate([[(w / 2, 0)], np.stack([np.cos(a) * w / 2, h - w * .45 + np.sin(a) * w * .45], 1), [(-w / 2, 0)]])
    k, s = math.cos(turn * RAD), math.sin(turn * RAD)
    return q @ np.array([[k, s], [-s, k]]) + (x, y)


def _formline(t, kind, c):
    """draws on the Ink t, whose X is measured from the middle to both sides; c = black, red, blue-green, ground"""
    k, r, g, o = c

    def eye(x, y, w, h, turn=0, iris=None):
        t.poly(ovoid(x, y, w, h, turn), k).poly(ovoid(x, y + .02 * h, w * .80, h * .70, turn), o)
        t.poly(ovoid(x, y + .02 * h, w * .52, h * .52, turn), iris or k).poly(ovoid(x, y + .05 * h, w * .22, h * .22, turn), o if not iris else k)

    def feather_(x, y, w, h, turn, a, b):
        t.poly(uform(x, y, w, h, turn), k)
        d = np.array([-math.sin(turn * RAD), math.cos(turn * RAD)])
        t.poly(uform(*(np.array([x, y]) + d * .05 * h), w * .64, h * .82, turn), o).poly(uform(*(np.array([x, y]) + d * .10 * h), w * .46, h * .62, turn), a)
        t.poly(uform(*(np.array([x, y]) + d * .12 * h), w * .20, h * .34, turn), b)
    if kind == "visor":                                          # face on a collar: ground black
        eye(9.5, 7.2, 10.5, 6.6, 4, r)
        t.line(path([(2.2, 9.0), (6, 11.6), (12, 11.9), (16.5, 9.6)], 24), np.interp(np.linspace(0, 1, 24), (0, .4, 1), (.7, 1.5, .5)), g)
        t.line(path([(1.2, 2.0), (6, 3.0), (12.5, 2.4), (17.2, 4.4)], 24), np.interp(np.linspace(0, 1, 24), (0, .5, 1), (.9, 1.5, .8)), r)
        t.poly(uform(1.6, 3.6, 2.6, 5.6, 8), g).poly(uform(1.6, 3.9, 1.2, 3.4, 8), k)
        for i in range(3):
            feather_(20.5 + 4.6 * i, 1.4, 4.2, 10.6 - .8 * i, 0, (r, g, r)[i], k)
        return
    if kind == "whale":                                          # hunting scene in thin black lines (whaler's hat)
        t.poly(np.array([(8, 4.6), (12, 6.4), (18, 6.9), (24, 5.9), (28, 4.8), (31.5, 6.6), (30.6, 4.4), (32, 2.6), (28, 3.6), (22, 3.0), (14, 2.9), (9, 3.3)]), k).poly(np.array([(17, 6.6), (19.5, 9.4), (20.2, 6.6)]), k)
        t.disc(11.2, 4.9, .45, o).line([(9.0, 4.0), (13.0, 3.9)], .22, o)
        t.line(path([(17, 6.8), (10, 9.6), (4, 9.4)], 14), .22, k).poly(np.array([(-1, 9.4), (1, 8.2), (6, 8.1), (8.6, 10.4), (6.4, 9.3), (1.6, 9.2)]), k)
        for x in (2.2, 4.4, 6.2):
            t.disc(x, 10.6, .5, k).line([(x, 9.2), (x, 10.4)], .5, k).line([(x, 10.0), (x + 1.2, 8.2)], .18, k)
        t.line([(0, 1.6), (45, 1.6)], .35, r).line([(0, 13.2), (45, 13.2)], .35, k)
        return
    # raven or eagle seen from the front, split along the middle
    eye(9.2, 9.8, 10.0, 6.4, -6)
    t.line(path([(1.6, 12.4), (5.6, 14.6), (11.0, 14.8), (16.0, 11.8)], 24), np.interp(np.linspace(0, 1, 24), (0, .4, 1), (.8, 1.9, .6)), k)
    t.poly(np.array([(0, 13.0), (2.2, 11.8), (3.6, 8.2), (2.8, 4.4), (1.2, 2.0), (0, 1.6)]), k).poly(np.array([(0, 11.4), (1.2, 10.4), (2.2, 8.0), (1.6, 5.6), (0, 4.6)]), g)
    t.line(path([(3.4, 5.0), (8, 4.4), (14.0, 5.0), (17.0, 7.6)], 24), np.interp(np.linspace(0, 1, 24), (0, .5, 1), (1.3, 1.8, .8)), r)
    t.line(path([(3.0, 2.6), (9, 2.0), (16.5, 2.9), (19.4, 6.6)], 24), np.interp(np.linspace(0, 1, 24), (0, .5, 1), (1.0, 1.5, .7)), k)
    for i in range(4):
        feather_(22.0 + 5.0 * i, 2.0 + .3 * i, 4.6, 11.5 - 1.1 * i, -6 + 3 * i, (r, g, r, g)[i], k)
    eye(23.6, 16.4, 5.4, 3.6, 8)
    t.line([(20.0, 1.2), (45, 1.2)], .8, k)


@functools.lru_cache(None)
def formline(kind, c, ground, w=84.0, h=20.0):
    """painting for a hat or collar -> colour and mask pictures; both halves are drawn as mirror images"""
    out = []
    for q in ((*c, ground), ("#ffffff",) * 3 + ("#000000",)):
        t = Ink(w, h, q[3], px=11)
        t.X = np.abs(t.X - w / 2)
        _formline(t, kind, q)
        out.append(t.c)
    return out


def paint_over(n, co, spec, c):
    """lays a formline painting over a finished colour; needs the attribute puv (see paintable)"""
    q = spec.split(",")
    a, m = formline(q[0], tuple(q[1:4]) if len(q) > 3 else ("#15120f", "#9a2a1c", "#3a7a74"), c, h=14.0 if q[0] == "visor" else 20.0)
    v = n.attr("puv")
    A, M = tex(n, picture("hg_fl_%s_%s" % (spec, c), a), None, vec=v), tex(n, picture("hg_flm_" + q[0], m), None, True, vec=v)
    worn = n.ramp(n.noise(7, 7, .75), .27, .40, .35, 1)
    return n.mix(n.math("MULTIPLY", M, worn, clamp=True), co, n.mix(n.ramp(n.noise(2.0, 5, .7), .35, .75), A, (.70, .66, .6), "MULTIPLY"))


def paintable(s, u0, u1, mat_, seam=180):
    """the outside of a Shell between two heights as an open sheet that carries picture coordinates for a painted material"""
    m = (s.u >= u0 - 1e-6) & (s.u <= u1 + 1e-6)
    n = s.P.shape[1]
    P = np.roll(s.P[m], -int(seam / 360 * n), 1)
    P = np.concatenate([P, P[:, :1]], 1)
    p = grid(P, wrap=False, mat=mat_)
    v = (s.u[m] - s.u[m][0]) / np.ptp(s.u[m])
    p.at["puv"] = np.stack(np.broadcast_arrays(np.linspace(0, 1, n + 1)[None], v[:, None], 0.0), -1).reshape(-1, 3)
    return p


@hat("spruce_hat")
def spruce_hat(fit, color="#b18a55", trim="#15120f", paint="raven", rings=0, R=20.5, knob=False, seed=0, red="#9a2a1c", blue="#3a7a74", ermine_=False):
    """woven spruce-root hat of the Tlingit and Haida: small flat crown, wide flaring brim, formline painting (raven, whale or None); rings: woven potlatch rings on the crown; knob: onion top of the Nootka whalers"""
    pr = [(0, 0), (4.9, 0), (4.9, 0), (5.3, -.5), (6.4, -5.0), (8.6, -9.4), (12.4, -12.8), (17.0, -15.2), (R, -16.4)]
    if knob:
        pr = [(0, 0), (1.0, -.15), (2.6, -1.4), (3.4, -3.4), (2.9, -5.2), (3.0, -6.0), (4.6, -7.4), (7.4, -11.5), (10.4, -15.6), (13.8, -19.4), (R * .82, -21.8)]
    s = wide(pr, 20.5 if not knob else 25.5, .38, 4, bumps=.15, seed=seed, n=88)
    m = "basket kind=twill %s size=.42" % hexa(color)
    top_ = s.top - (6.2 if not knob else 9.0)
    P = [s.part(m, u1=0, uv="flat"), s.part(m, u0=top_ - .8, uv="polar"), headring(fit, mat_="basket kind=twill %s" % hexa(color)), s.ringcord(0, .16, "straw " + mix_(hexa(color), "#3a2616", .4), off=0, twist=True)]
    body_ = paintable(s, -.05, top_, m + (" paint=%s,%s,%s,%s" % (paint, hexa(trim), red, blue) if paint else ""))
    P.append(body_)
    P += [s.ringcord(u, .07, "straw " + mix_(hexa(color), "#3a2616", .35), off=.03) for u in (.9, 1.5, s.top * .45, s.top * .62)]
    for i in range(rings):
        P.append(on_top(s, lathe([(3.4, .05), (4.4, .05), (4.55, .5), (4.4, 1.4), (4.55, 2.3), (4.35, 2.75), (3.3, 2.8)], 34, "basket kind=twill %s size=.42" % mix_(hexa(color), "#d8c090", .25)).move(0, 0, 2.8 * i), 0))
    if rings:
        P.append(on_top(s, lathe([(3.4, 0), (3.2, .12), (0, .2)], 24, m).move(0, 0, 2.8 * rings - .1), 0))
        if ermine_:
            X = np.array([s.P[-1, 0] + s.axis * (2.8 * rings - .3), s.P[-1, 0] + s.axis * (2.8 * rings + 1.8) + (-2.0, 1.5, 0), s.P[-1, 0] + s.axis * (2.8 * rings - 1.0) + (-5.0, 4.0, 0), s.P[-1, 0] + s.axis * (2.8 * rings - 10) + (-6.0, 5.2, 0)])
            P.append(ermine(path(X, 16), .8, seed))
    P.append(chin((86, 5.2), r=.12, mat="leather #6a4a2c", fit=fit, tie=5))
    return P, dict(front=6, side=4.8, back=2.8)


also("spruce_hat_plain", "spruce_hat", paint=None)
also("potlatch_hat", "spruce_hat", rings=5, ermine_=True)
also("whaler_hat cedar_hat", "spruce_hat", paint="whale", knob=True, color="#cdb78c")


def far_from(P, line):
    """distance of points from a chain of points"""
    L = np.asarray(line, float)
    d = np.full(len(P), 1e9)
    for a, b in zip(L[:-1], L[1:]):
        e = b - a
        k = np.clip(((P - a) @ e) / max(e @ e, 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - a - k[:, None] * e, axis=1))
    return d


class Dab:
    """paints a carved piece: vertex colours pc and their strength pm for the material 'carved'"""

    def __init__(self, part):
        n = len(part.v)
        self.p, self.P = part, np.stack([part.v[:, 0], np.abs(part.v[:, 1]), part.v[:, 2]], 1)
        part.at["pc"], part.at["pm"] = np.zeros((n, 3)), np.zeros(n)

    def __call__(self, d, color, soft=.12):
        """colour where the distance d is below 0"""
        m = np.clip(.5 - np.asarray(d, float) / (2 * soft), 0, 1)
        self.p.at["pc"] += (np.array(mat.rgb(color)) - self.p.at["pc"]) * np.where(self.p.at["pm"] < .01, (m > .01), m)[:, None]
        self.p.at["pm"] = np.maximum(self.p.at["pm"], m)
        return self


def visor_collar(fit, color, spec, seed=0):
    """bentwood collar of a Tlingit warrior: covers neck and face up to the eyes, painted, bound with hide"""
    a = np.arange(80) * np.pi / 40
    w, d = fit
    R = []
    for r, z, t in ((0, -.4, 0), (0, -.4, .7), (.15, -4.5, .7), (.55, -9.0, .7), (1.5, -13.6, .7), (1.5, -13.6, 0), (.55, -9.0, 0), (.15, -4.5, 0), (0, -.4, 0)):
        c = np.cos(a)
        R.append(np.stack([.4 + (12.6 * d + r + t) * c, (10.7 * w + r * 1.9 + t) * np.sin(a), z - .9 * np.exp(-((1 - c) / .10) ** 2) * (z > -1) - 1.2 * np.maximum(c, 0) ** 4 * (z < -13)], 1))
    q = np.array(R)
    s = Shell(refined(q[1:5][::-1], 14), 0)
    P = [paintable(s, 0, s.top, "carved %s paint=%s" % (color, spec)), grid(refined(q[[0, 7, 6, 5]], 8), wrap=True, mat="carved " + color)]
    P += [tube(q[1], .55, 8, "leather #6a4326", closed=True), tube(q[4], .45, 8, "leather #6a4326", closed=True)]
    P += [tube([s.at(x, s.top - .15, .28), s.at(x + 1.2, s.top - 1.3, .12)], .09, 5, "rope #c8b48a") for x in range(0, 360, 7)]
    return P


def refined(P, n):
    """more rows between the rings of a surface"""
    P = np.asarray(P, float)
    t = np.linspace(0, len(P) - 1, n)
    i = np.minimum(t.astype(int), len(P) - 2)
    return P[i] + (P[i + 1] - P[i]) * (t - i)[:, None, None]


@hat("clan_helmet")
def clan_helmet(fit, color="#6b4629", trim="#16120f", animal="raven", red="#9c2b1c", blue="#3f8078", fur_=None, visor=False, copper=True, hair_="#17130f", seed=0, res=.42):
    """carved and painted wooden war helmet of the Tlingit. animal: raven eagle wolf bear orca face; fur_: bear skin on the crown (colour), visor: with the painted collar up to the eyes, copper: eyes and brows covered with copper"""
    from .sdf import Sculpt
    w, d = fit
    A = np.array([13.2 * d, 11.2 * w, 10.6 if animal != "face" else 12.4])
    O_ = np.array([-.7, 0, 5.6])

    def on(a, e, off=0.0):
        """point on the bowl at angle a, height e (degrees), and its frame: outwards, to the left, up"""
        D = np.array([math.cos(e * RAD) * math.cos(a * RAD), math.cos(e * RAD) * math.sin(a * RAD), math.sin(e * RAD)])
        n = unit(D / A)
        l = unit(np.cross((0, 0, 1.0), n))
        return O_ + D * A + n * off, np.stack([n, l, np.cross(n, l)], 1)
    s = Sculpt(sym=True)
    s.ell(O_, A)
    P, late = [], []

    def eye(a, e, W=2.7, H=1.9, tilt=0.0):
        p, R = on(a, e)
        R = R @ rot("x", tilt)
        s.ell(p + R[:, 0] * .1, (1.0, W * 1.25, H * 1.25), k=.30, R=R)
        s.ell(p + R[:, 0] * 1.35, (1.0, W * .98, H * .98), k=.18, R=R, mode="cut")
        s.ell(p + R[:, 0] * .15, (1.0, W * .56, H * .62), k=.10, R=R)
        q = lambda P: np.linalg.norm(((P - p) @ R) / (99, W, H), axis=1)
        late.append(lambda b: (b((q(b.P) - 1.28) * H, trim), b((q(b.P) - 1.0) * H, blue), b((q(b.P) - .62) * H, "#d8cbb0" if not copper else "#a8623a"), b((q(b.P) - .34) * H, trim)))

    def brow(pts, r, c=trim):
        X = [on(*q, .15)[0] for q in pts]
        s.line(X, r, k=.35)
        late.append(lambda b: b(far_from(b.P, X) - max(r) * 1.25, c if not copper else "#9a5a34"))

    def teeth(line, n, size=.42):
        X = path(line, n)
        T = unit(np.gradient(X, axis=0))
        for sg in (1, -1):
            for x, t in zip(X, T):
                P.append(ball(size, "ivory #e0d6be", 8, (.75, .8, 1.25)).move(x[0], sg * x[1], x[2]))
    if animal == "raven":
        s.cap((7.5, 0, 9.6), (21.0, 0, 8.6), 3.9, 1.7, k=1.5, flat=((0, 1, 0), .82))
        s.line([(20.4, 0, 8.7), (23.4, 0, 7.6), (24.6, 0, 6.0)], [1.65, 1.0, .35], k=.6)
        s.cap((7.5, 0, 6.7), (20.6, 0, 5.9), 2.6, .95, k=.8, flat=((0, 1, 0), .9))
        lip = [(23.2, .2, 6.35), (20.0, 1.55, 6.95), (14.5, 2.75, 7.35), (10.2, 4.6, 7.7), (7.6, 7.6, 7.6)]
        s.line(lip, [.12, .20, .26, .24, .12], k=.15, mode="cut")
        s.ell((14.2, 2.35, 10.2), (1.7, .7, .55), k=.25, R=rot("z", -8) @ rot("y", 6), mode="cut")
        late.append(lambda b: (b(np.maximum(10.6 - b.P[:, 0], np.abs(b.P[:, 1]) - 4.4), trim), b(far_from(b.P, lip) - .55, red), b(np.linalg.norm((b.P - (14.2, 2.35, 10.2)) / (2.2, 1.4, .9), axis=1) - 1, red)))
        eye(46, 22)
        brow([(12, 40), (32, 47), (58, 44), (76, 30)], [.75, 1.15, 1.0, .45])
    if animal == "eagle":
        s.cap((7.5, 0, 9.4), (15.0, 0, 9.9), 4.0, 2.9, k=1.4, flat=((0, 1, 0), .84))
        s.line([(14.6, 0, 9.9), (18.4, 0, 8.9), (20.4, 0, 6.2), (20.3, 0, 3.7)], [2.8, 2.1, 1.25, .35], k=.7, flat=((0, 1, 0), .85))
        s.cap((7.5, 0, 6.0), (16.2, 0, 5.2), 2.5, 1.1, k=.7)
        lip = [(18.8, .6, 5.9), (15.6, 2.0, 6.7), (11.6, 3.6, 7.0), (8.4, 7.0, 7.4)]
        s.line(lip, [.14, .25, .28, .14], k=.15, mode="cut")
        s.ell((12.6, 2.6, 10.6), (1.3, .7, .6), k=.25, mode="cut")
        late.append(lambda b: (b(np.maximum(9.8 - b.P[:, 0], np.abs(b.P[:, 1]) - 4.6), "#b8862e" if not copper else trim), b(far_from(b.P, lip) - .55, red), b(np.linalg.norm((b.P - (12.6, 2.6, 10.6)) / (1.7, 1.4, .9), axis=1) - 1, red)))
        eye(46, 22)
        brow([(10, 34), (30, 42), (56, 42), (76, 30)], [.9, 1.3, 1.1, .5])
    if animal in ("wolf", "bear"):
        b_ = animal == "bear"
        L = 17.6 if b_ else 21.0
        s.cap((7.0, 0, 9.0), (L, 0, 8.6), 5.0, 3.4 if b_ else 3.0, k=1.6, flat=((0, 0, 1), .80))
        s.cap((6.5, 0, 5.4), (L - 1.6, 0, 4.5), 4.6, 2.9, k=1.0, flat=((0, 0, 1), .62))
        s.ell((L + 2.2, 0, 9.9), (1.7, 2.6, 1.5), k=.5)
        s.ball((L + 3.5, 1.25, 9.9), .75, k=.25, mode="cut")
        lip = [(L + 3.4, .1, 6.6), (L + 2.2, 2.0, 6.7), (L - 2, 3.7, 6.7), (11.5, 5.4, 6.9), (8.0, 8.0, 7.5)]
        s.line(lip, [.75, .85, .95, .85, .35], k=.25, mode="cut")
        s.line([np.array(q) + (0, .25, 1.25) for q in lip], [.55, .60, .62, .55, .3], k=.3)
        s.line([np.array(q) + (0, .25, -1.25) for q in lip], [.45, .50, .52, .5, .3], k=.3)
        late.append(lambda b: (b(far_from(b.P, [np.array(q) + (0, .25, 1.25) for q in lip]) - .75, red), b(far_from(b.P, [np.array(q) + (0, .25, -1.25) for q in lip]) - .65, red), b(far_from(b.P, lip) - .75, "#3a120c"), b(np.linalg.norm((b.P - (L + 2.4, 0, 9.9)) / (2.0, 2.9, 1.7), axis=1) - 1, trim)))
        teeth([np.array(q) + (-.25, -.15, .62) for q in lip[:4]], 13, .40)
        teeth([np.array(q) + (-.35, -.20, -.62) for q in lip[:4]], 12, .36)
        eye(46, 27, 2.6, 1.7, 8)
        brow([(12, 40), (32, 50), (56, 48), (74, 36)], [.6, 1.0, .9, .4])
        e, R = on(58, 58)
        if b_:
            s.ell(e + R[:, 0] * 1.2, (1.0, 2.6, 2.8), k=.5, R=rot("z", 28))
            s.ell(e + R[:, 0] * 1.4 + (1.1, 0, .2), (1.0, 1.5, 1.6), k=.3, R=rot("z", 28), mode="cut")
        else:
            s.cap(e, e + np.array([-.4, 1.0, 6.2]), 2.1, .5, k=.6, flat=((1, 0, 0), .50))
            s.cap(e + (1.1, .1, .8), e + (.7, .8, 4.6), .9, .3, k=.3, mode="cut")
        late.append(lambda b: b(np.linalg.norm((b.P - (e + ((R[:, 0] * 1.4 + (.6, 0, .5)) if b_ else (1.0, .45, 2.6)))) / ((1.5, 1.6, 1.7) if b_ else (.75, .85, 2.3)), axis=1) - 1, red))
    if animal == "orca":
        s.ell((6.8, 0, 8.4), (10.4, 9.4, 6.4), k=1.5)
        lip = [(17.4, .1, 7.0), (16.0, 3.6, 6.9), (12.6, 6.6, 6.8), (8.0, 9.0, 7.4), (4.8, 10.4, 8.8)]
        s.line(lip, [.75, .85, .85, .7, .3], k=.25, mode="cut")
        s.line([np.array(q) + (0, .2, 1.15) for q in lip], [.5, .55, .55, .5, .3], k=.3)
        s.line([np.array(q) + (0, .2, -1.15) for q in lip], [.45, .5, .5, .45, .3], k=.3)
        late.append(lambda b: (b(.0 * b.P[:, 0] - 1, trim), b(far_from(b.P, [np.array(q) + (0, .2, 1.15) for q in lip]) - .7, red), b(far_from(b.P, [np.array(q) + (0, .2, -1.15) for q in lip]) - .6, red), b(far_from(b.P, lip) - .7, "#3a120c")))
        teeth([np.array(q) + (-.3, -.25, .55) for q in lip[:4]], 13, .42)
        teeth([np.array(q) + (-.4, -.30, -.55) for q in lip[:4]], 12, .38)
        eye(50, 24, 2.9, 1.7, 10)
        z = O_[2] + A[2]
        f = path([(-3.6, z - 1.2), (-.4, z + 5), (-4.0, z + 13.5), (-7.2, z + 17.5), (-7.8, z + 13), (-7.6, z + 6), (-9.0, z - 1.8)], 40, True)
        P.append(plate(f, 1.0, "carved %s" % color, bevel=.25, plane="xz"))
        g = P[-1]
        g.at["pc"], g.at["pm"] = np.tile(mat.rgb(trim), (len(g.v), 1)), np.ones(len(g.v))
        k_ = (np.linalg.norm(g.v[:, (0, 2)] - (-5.6, z + 5.4), axis=1) < 2.0)
        g.at["pc"][k_] = mat.rgb(red)
        P += [ball(1.35, "copper wear=.4", 18, (1, .45, 1)).move(-5.4, sg * .45, z + 5.2) for sg in (1, -1)] + [tuft(np.array([-7.2 + .2 * i, 0, z + 17 - 3.2 * i]), (-1, 0, .3), 5.5, hair_, 60, .4, .2, .04, i) for i in range(4)]
    if animal == "face":                                         # an ancestor's face looks out over the brow
        s.line([on(0, 58, .1)[0], on(0, 44, .9)[0], on(0, 33, 2.0)[0]], [.8, 1.05, 1.35], k=.55)
        s.ell(on(11, 31, .4)[0], (1.1, 1.0, .8), k=.4, R=on(11, 31)[1])
        s.ell(on(30, 24, -.5)[0], (1.6, 3.0, 2.0), k=.9, R=on(30, 24)[1])
        lipo = [on(a, 18.5 - 3 * (abs(a) / 34) ** 2, .35)[0] for a in (0, 12, 24, 34)]
        lipu = [on(a, 6.0 + 5 * (abs(a) / 34) ** 2, .30)[0] for a in (0, 12, 24, 34)]
        s.line(lipo, [.75, .75, .65, .45], k=.3)
        s.line(lipu, [.75, .75, .65, .45], k=.3)
        mid = [(p + q) / 2 for p, q in zip(lipo, lipu)]
        s.line(mid, [.8, .75, .6, .3], k=.25, mode="cut")
        late.append(lambda b: (b(-1 + 0 * b.P[:, 0] + (b.P[:, 0] < 2.5) * 2, blue, .3), b(far_from(b.P, mid) - 1.0, "#2a0f0a"), b(far_from(b.P, lipo) - 1.0, red), b(far_from(b.P, lipu) - 1.0, red), b(np.linalg.norm(b.P - on(9, 27, 1.1)[0], axis=1) - .55, "#2a0f0a")))
        teeth(np.array(mid[:3]) + (-.15, 0, .25), 7, .42)
        eye(23, 42, 2.6, 1.7, -4)
        brow([(5, 55), (18, 61), (36, 57), (50, 44)], [.55, .95, .85, .4])
        e, R = on(74, 32)
        s.ell(e + R[:, 0] * .5, (1.0, 1.7, 2.8), k=.4, R=R)
        s.ell(e + R[:, 0] * 1.3, (.8, .9, 1.7), k=.3, R=R, mode="cut")
        for sg in (1, -1):
            P.append(tuft(on(sg * 10, 20, .6)[0], (.7, sg * .8, -.6), 3.0, hair_, 120, .5, .3, .04, seed))
        P.append(tuft(on(0, 1, .5)[0], (.6, 0, -1), 4.0, hair_, 160, .6, .3, .04, seed))
    s.ell(O_ + (0, 0, -1.6), A - (1.5, 1.7, .6), k=.2, mode="cut")
    s.box((0, 0, -7.3), (60, 60, 11.2), k=.25, R=rot("y", -7), mode="cut")
    f = s.mesh(res, lo=(-15, -13, 2), hi=(27, 13, 26), mat="carved %s wear=.4" % color)
    b = Dab(f)
    for g in late:
        g(b)
    rim = np.array([on(a, 0)[0] for a in range(0, 360, 6)])
    P.append(f)
    if fur_:
        P.append(coat(f, 6500, 2.6, fur_, lambda p, N: np.stack([-1 - 0 * p[:, 0], .2 * p[:, 1] / 8, -.35 - .05 * np.abs(p[:, 1])], 1), .40, seed, .05, None, .2, .05, 3, share=lambda p: smooth(p[:, 0] * .75 - p[:, 2] * .8 + .25 * np.abs(p[:, 1]), -1.5, -5.5) * (p[:, 2] > 3.4)))
    elif animal != "orca" and hair_:                             # bristles of hair along the top
        for i, (a, e) in enumerate(((0, 80), (40, 74), (-40, 74), (100, 72), (-100, 72), (180, 76), (180, 58))):
            p, R = on(a, e)
            P.append(tuft(p, R[:, 0] + (0, 0, .5), 8.0 if animal == "face" else 5.0, hair_ if animal != "face" else "#4a3a26", 110, .5, .15, .035, i))
    P.append(chin((82, 5.0), r=.16, mat="leather #4a2e1a", fit=fit, twist=False))
    if visor:
        P += visor_collar(fit, color, "visor,%s,%s,%s" % ("#17130f", red, blue), seed)
    return P, dict(front=5.4, side=4.4, back=3.0)


also("raven_helmet kalyaan", "clan_helmet", animal="raven", fur_="#4a3020", color="#3a281a")
also("eagle_helmet", "clan_helmet", animal="eagle")
also("wolf_helmet", "clan_helmet", animal="wolf", copper=False)
also("bear_helmet", "clan_helmet", animal="bear")
also("orca_helmet", "clan_helmet", animal="orca", copper=False)
also("face_helmet tlingit_warrior", "clan_helmet", animal="face", copper=False, visor=True, color="#8a6038")


@hat("frontlet")
def frontlet(fit, color="#7a5232", trim="abalone", red="#9c2b1c", blue="#3f8078", seed=0, whiskers=34, ermines=13):
    """chief's headdress of the Northwest Coast: carved forehead plate with inlaid abalone, sea lion whiskers and a train of ermine skins"""
    from .sdf import Sculpt
    s = cap([(1.0, .2, 4), (.97, .3, 7.5, .3), (.72, .2, 10.2, .8), (.3, 0, 11.6, 1), (0, 0, 11.8, 1)], "wool #2a1a16", fit, (6.4, 4.8, 1.8), .1, 3, seed, .8)
    e = s.belt(.05, 5.6, .5, "fur #ece6d9", sink=.02)
    P = [s.part("wool #2a1a16"), e, coat(e, 2600, 1.3, "#ece6d9", (0, 0, -1), .45, seed, .05)]
    t = Sculpt(sym=True)
    t.box((0, 0, 0), (.7, 7.4, 8.4), k=.1, round=.6)
    t.ell((.6, 0, -.2), (1.8, 5.0, 6.2), k=.5)
    t.line([(2.2, 0, 2.6), (3.3, 0, .8), (3.6, 0, -.5)], [.6, .75, .95], k=.4)
    t.ell((3.1, .9, -.6), (.6, .6, .5), k=.3)
    t.line([(2.0, .8, 3.6), (1.95, 2.6, 4.2), (1.2, 4.4, 3.0)], [.45, .60, .35], k=.25)
    t.ell((1.75, 2.35, 2.0), (.75, 1.65, 1.05), k=.2)
    t.ell((2.55, 2.35, 2.0), (.45, 1.25, .75), k=.1, mode="cut")
    t.ell((2.0, 2.35, 2.0), (.45, .72, .58), k=.1)
    up, lo = [(2.75, 0, -2.0), (2.5, 1.6, -2.1), (1.7, 3.2, -2.6)], [(2.6, 0, -3.8), (2.35, 1.6, -3.7), (1.7, 3.2, -3.0)]
    t.line(up, [.5, .5, .35], k=.2)
    t.line(lo, [.5, .5, .35], k=.2)
    t.line([(2.7, 0, -2.9), (1.8, 2.9, -2.8)], [.42, .3], k=.12, mode="cut")
    f = t.mesh(.26, mat="carved %s wear=.25" % color)
    b = Dab(f)
    e = lambda k: np.linalg.norm((b.P - (2.0, 2.35, 2.0)) / (99, 1.65 * k, 1.05 * k), axis=1) - 1
    b(np.maximum(-1.2 - 0 * b.P[:, 0], 0.0 - b.P[:, 0]) * (np.linalg.norm(b.P[:, 1:] / (5.2, 6.4), axis=1) > 1.02) + (np.linalg.norm(b.P[:, 1:] / (5.2, 6.4), axis=1) <= 1.02) * 1.0, blue)
    b(e(1.15), "#16120f")(e(.8), "#ddd2b8")(e(.45), "#16120f")(far_from(b.P, [(2.0, .8, 3.6), (1.95, 2.6, 4.2), (1.2, 4.4, 3.0)]) - .62, "#16120f")(far_from(b.P, up) - .55, red)(far_from(b.P, lo) - .55, red)(far_from(b.P, [(2.7, 0, -2.9), (1.8, 2.9, -2.8)]) - .36, "#2a0f0a")
    b(np.linalg.norm((b.P - (3.4, .8, -.8)) / (1, .5, .4), axis=1) - 1, red)
    G = [f]
    for y, z in [(y, 7.35) for y in np.linspace(-6.3, 6.3, 6)] + [(sg * 6.3, z) for z in np.linspace(-6.9, 4.9, 6) for sg in (1, -1)]:
        G.append(box(.34, 1.9, 1.9, trim, .12).move(.82, y, z))
    g = join(G)
    m = s.frame(0, 4.6, .9)
    g.v[:, 0] -= .030 * g.v[:, 1] ** 2                            # bent round the brow
    P.append(g.rot("y", -4).move(*(m[:3, 3] + (.2, 0, 3.2))))
    a = np.linspace(-150, 150, whiskers)
    W = [tube(np.stack([-.9 * q ** 2 * 3 + 0 * q, .3 * q, q * 30], 1), np.linspace(.075, .02, 9), 4, "bone #d8c9a0") for q in [np.linspace(0, 1, 9)]]
    rng = RNG(seed)
    P += [aim(W[0].scale(rng.uniform(.8, 1.1)), s.at(x, 6.2, .2), s.normal(x, 6) * .34 + (0, 0, 1), s.normal(x, 6)) for x in a]
    Q = []
    for i, x in enumerate(np.linspace(72, 288, ermines)):
        l = 30 + 6 * math.sin(i * 2.1) + (8 if 110 < x < 250 else 0)
        Q.append(ermine(hang(s.at(x, 2.4 - 1.6 * (i % 2), .6), l, s.normal(x, 1) * .8, 16, fit, 1.0 + .7 * (i % 2)), .95, seed + i, n=520))
    P.append(trail(join(Q)))
    return P, dict(front=6.6, side=5.0, back=0.0)


also("maori_comb", "maori_topknot", at=(), band=None)
