"""Horses and everything they wear.
All places are given in the horse's own frame: +X to the head, +Y to its left side, +Z up, ground at 0, 1 unit = 13.46 cm. The game's horse rig faces -Y; put() turns the parts."""
import hashlib, inspect, math, os, pickle
import numpy as np
from .core import *
from .sdf import Sculpt, smin, smax
from .figure import Figure, rig, OUT
from . import mat

RIG = "Cavalry_HorseArmor_A"
TURN = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])           # horse frame -> rig frame
_sk = rig(RIG)["skeletons"][0]
J = {n[5:]: TURN.T @ _sk["world"][i][:3, 3] for i, n in enumerate(_sk["names"]) if n.startswith("skin_")}    # joints in the horse frame


# ================================================================ sculpting tools
def sstep(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Flesh(Sculpt):
    """Sculpt with drawn sections (prof), quick meshing at graded cell size (skin) and local frames (at)"""
    O, B, S = np.zeros(3), np.eye(3), 1.0

    def __init__(self, sym=True):
        super().__init__(sym)

    def at(self, o=(0, 0, 0), B=None, s=1.0):
        """from now on places are given in a local frame: origin o, columns of B are its axes, s its scale"""
        self.O, self.B, self.S = np.asarray(o, float), np.eye(3) if B is None else np.asarray(B, float), s
        return self

    def _p(self, p):
        return self.O + self.S * (np.asarray(p, float) @ self.B.T)

    def ball(self, c, r, k=.05, mode="add"):
        return super().ball(self._p(c), r * self.S, k * self.S, mode)

    def ell(self, c, r, k=.05, R=None, mode="add"):
        return super().ell(self._p(c), np.asarray(r, float) * self.S, k * self.S, self.B @ (np.eye(3) if R is None else R), mode)

    def cap(self, a, b, ra, rb=None, k=.05, mode="add", flat=None):
        flat = None if flat is None else (self.B @ np.asarray(flat[0], float), flat[1])
        return super().cap(self._p(a), self._p(b), ra * self.S, (ra if rb is None else rb) * self.S, k * self.S, mode, flat)

    def line(self, P, r, k=.05, mode="add", flat=None):
        flat = None if flat is None else (self.B @ np.asarray(flat[0], float), flat[1])
        return super().line(self._p(P), np.asarray(r, float) * self.S, k * self.S, mode, flat)

    def prof(self, rows, cols="t lo hi w", o=(0, 0, 0), a=(1, 0, 0), u=(0, 0, 1), k=.1, mode="add"):
        """solid from drawn sections across the axis a. columns: t place along a; lo, hi lowest and highest point along u; w half width (wi: towards the middle);
        yc centre in y; mid 0-1 height of the widest place; nt, nb roundness above and below (2 = ellipse, 1.5 = roof, 3 = box)"""
        T = spline_table(rows, 240)
        c = {n: T[:, i] for i, n in enumerate(cols.split())}
        a, u = np.asarray(a, float) / np.linalg.norm(a), np.asarray(u, float)
        u = u - a * (u @ a)
        u /= np.linalg.norm(u)
        s = np.array([0, 1.0, 0])
        S, t0, t1 = self.S, c["t"][0], c["t"][-1]
        A, U, W, O = self.B @ a, self.B @ u, self.B @ s, self._p(o)

        def fn(P):
            q = (P - O) / S
            t, v, y = q @ A, q @ U, q @ W
            tc = np.clip(t, t0, t1)
            g = lambda n, d=None: np.interp(tc, c["t"], c[n]) if n in c else d
            lo, hi, w = g("lo"), g("hi"), g("w")
            m = lo + (hi - lo) * g("mid", .5)
            y = y - g("yc", 0.0)
            if "wi" in c:
                w = np.where(y > 0, w, g("wi"))
            up = v > m
            h = np.maximum(np.where(up, hi - m, m - lo), 1e-4)
            n = np.where(up, g("nt", 2.0), g("nb", 2.0))
            w = np.maximum(w, 1e-4)
            x, z = np.maximum(np.abs(y) / w, 1e-9), np.maximum(np.abs(v - m) / h, 1e-9)
            f = (x ** n + z ** n) ** (1 / n)
            e = (f - 1) / np.hypot((x / f) ** (n - 1) / w, (z / f) ** (n - 1) / h)
            dt = np.abs(t - tc)
            return np.where(dt > 0, np.hypot(np.maximum(e, 0), dt) + np.minimum(e, 0) * 0, e) * S
        w = c["w"] if "wi" not in c else np.maximum(c["w"], c["wi"])
        yc = c.get("yc", np.zeros(len(T)))
        C = np.concatenate([c["t"][:, None] * a + c[n][:, None] * u + (yc + sg * w)[:, None] * s for n in ("lo", "hi") for sg in (-1, 1)]) + np.asarray(o, float)
        C = self._p(C)
        return self.add(fn, k * S, mode, (C.min(0), C.max(0)))

    def bumps(self, fn, lo, hi):
        """fn(places in the local frame) -> height added to the skin, only between the corners lo and hi"""
        C = self._p([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        O, B, S = self.O, self.B, self.S
        self.ops.append(("bump", 0, lambda P: fn((P - O) @ B / S) * S, (C.min(0), C.max(0))))
        return self

    # ---- evaluation: each op is only looked at near its box
    def __call__(self, P):
        P = np.asarray(P, float)
        Q = np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1) if self.sym else P
        d = np.full(len(Q), 1e3)
        if not len(Q):
            return d
        lo, hi = Q.min(0), Q.max(0)
        for mode, k, fn, bb in self.ops:
            pad = 1.7 * k + .35
            if bb is not None:
                if (lo > bb[1] + pad).any() or (hi < bb[0] - pad).any():
                    continue
                m = ((Q > bb[0] - pad) & (Q < bb[1] + pad)).all(1)
                if not m.any():
                    continue
                if not m.all():
                    e = fn(Q[m])
                    d[m] = smin(d[m], e, k) if mode == "add" else smax(d[m], -e, k) if mode == "cut" else d[m] - e
                    if mode == "add":
                        gap = np.sqrt((np.maximum(np.maximum(bb[0] - Q[~m], Q[~m] - bb[1]), 0) ** 2).sum(1))
                        d[~m] = np.minimum(d[~m], gap)
                    continue
            e = fn(Q)
            d = smin(d, e, k) if mode == "add" else smax(d, -e, k) if mode == "cut" else d - e
        return d

    def skin(self, h=.15, lens=(), mat="skin", snap=3, block=12):
        """the surface as quads of size h; lenses (see lens) pack the cells finer in places. A symmetric body is built as one half and mirrored"""
        def out(q):
            for f, _ in lens[::-1]:
                q = f(q)
            return q
        lo, hi = self.lo.copy(), self.hi.copy()
        C = np.array([[x, y, z] for x in np.linspace(lo[0], hi[0], 7) for y in np.linspace(lo[1], hi[1], 5) for z in np.linspace(lo[2], hi[2], 7)])
        for _, g in lens:
            C = g(C)
        lo, hi = C.min(0) - 3 * h, C.max(0) + 3 * h
        if self.sym:
            lo[1] = -h
        v, f = nets(lambda q: self(out(q)), lo, hi, h, block, self.sym)
        v = out(v)
        for _ in range(snap):
            e = h * .15
            g = np.zeros_like(v)
            for s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                g += self(v + e * np.array(s)) [:, None] * np.array(s)
            v = v - g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9) * np.clip(self(v), -h * .7, h * .7)[:, None]
        return Part(v, f, mat=mat)


def nets(fn, lo, hi, h, block=12, sym=False):
    """surface nets, block by block. sym: the first layer of cells lies at y -h..0 and mirrors the second"""
    n = np.ceil((np.asarray(hi) - lo) / h).astype(int) + 1
    F = np.ones(tuple(n + 1), np.float32)
    nb = (n + block) // block
    ci = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing="ij"), -1).reshape(-1, 3)
    d = np.concatenate([fn(lo + (c + .5) * block * h) for c in np.array_split(ci, max(1, len(ci) // 400))])
    ci = ci[np.abs(d) < block * h * .95 + .25]
    o = np.stack(np.meshgrid(*[np.arange(block)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for c in ci:
        ix = c * block + o
        ix = ix[(ix <= n).all(1)]
        F[ix[:, 0], ix[:, 1], ix[:, 2]] = fn(lo + ix * h)
    I = F < 0
    s = sum(I[i:i + n[0], j:j + n[1], k:k + n[2]].astype(np.uint8) for i in (0, 1) for j in (0, 1) for k in (0, 1))
    c = (s > 0) & (s < 8)
    if sym:
        c[:, 0] = False
    cell = np.stack(np.nonzero(c), 1)
    idx = np.full(tuple(n), -1, int)
    idx[c] = np.arange(len(cell))
    cor = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    val = np.stack([F[cell[:, 0] + a, cell[:, 1] + b, cell[:, 2] + e] for a, b, e in cor], 1).astype(float)
    acc, cnt = np.zeros((len(cell), 3)), np.zeros(len(cell))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(cor[a] - cor[b]).sum() == 1:
                x, y = val[:, a], val[:, b]
                m = (x < 0) != (y < 0)
                t = np.where(m, x / np.where(m, x - y, 1), 0)
                acc += np.where(m[:, None], cor[a] + (cor[b] - cor[a]) * t[:, None], 0)
                cnt += m
    v = lo + (cell + acc / np.maximum(cnt, 1)[:, None]) * h
    N = len(v)
    if sym:
        idx[:, 0] = np.where(idx[:, 1] >= 0, idx[:, 1] + N, -1)
    q, mid = [], []
    for ax in range(3):
        b, e = (ax + 1) % 3, (ax + 2) % 3
        sl = [slice(0, n[i]) for i in range(3)]
        A = I[tuple(sl)]
        sl[ax] = slice(1, n[ax] + 1)
        B = I[tuple(sl)]
        p = np.stack(np.nonzero(A != B), 1)
        p = p[(p[:, b] > 0) & (p[:, e] > 0)]
        if sym:
            p = p[p[:, 1] > 0]
        eb, ee = np.eye(3, dtype=int)[b], np.eye(3, dtype=int)[e]
        g = lambda z: idx[z[:, 0], z[:, 1], z[:, 2]]
        fq = np.stack([g(p - eb - ee), g(p - ee), g(p), g(p - eb)], 1)
        inside = A[p[:, 0], p[:, 1], p[:, 2]]
        fq[~inside] = fq[~inside][:, ::-1]
        ok = (fq >= 0).all(1)
        q.append(fq[ok])
        mid.append((p[ok][:, 1] == 1) & (ax != 1))
    q, mid = np.concatenate(q), np.concatenate(mid)
    if sym:
        half = q[~mid]
        q = np.concatenate([half, (half[:, ::-1] + N) % (2 * N), q[mid]])
        v = np.concatenate([v, v * (1, -1, 1)])
    return v, q


def lens_end(o, a, t0, t1, scale, c=(0, 0, 0)):
    """packs the cells beyond a place along the axis a (from o): normal before t0, `scale` times as big after t1; c: a point on the middle line of that end"""
    o, a = np.asarray(o, float), np.asarray(a, float) / np.linalg.norm(a)
    c = np.asarray(c, float) - o
    c = c - a * (c @ a)
    r = np.linspace(-60, 60, 12001)
    m = (r[1:] + r[:-1]) / 2
    sg = lambda x: 1 - (1 - scale) * sstep(x, t0, t0 + (t1 - t0) / (.5 + .5 * scale))
    T = np.concatenate([[0], np.cumsum(sg(m) * np.diff(r))])
    T += t0 - np.interp(t0, r, T)

    def f(P):
        d = P - o
        t = d @ a
        e = d - t[:, None] * a - c
        return o + np.interp(t, r, T)[:, None] * a + c + e * sg(t)[:, None]

    def g(P):
        d = P - o
        t = d @ a
        e = d - t[:, None] * a - c
        t = np.interp(t, T, r)
        return o + t[:, None] * a + c + e / sg(t)[:, None]
    return f, g


def lens_ball(c, k, b, sym=True):
    """packs the cells round c by the factor 1 - k, all within the radius b"""
    c = np.asarray(c, float)

    def f(P):
        P = P.copy()
        for s in ((1, -1) if sym and c[1] else (1,)):
            d = P - c * (1, s, 1)
            r = np.linalg.norm(d, axis=1) / b
            P -= d * (k * np.where(r < 1, 1 - r * r, 0) ** 2)[:, None]
        return P
    return f, lambda P: P


def lens_low(z1, z0, scale):
    """below z0 the cells are `scale` times as high"""
    def G(r):
        t = np.clip(r / (z1 - z0), 0, 1)
        return r - (1 - scale) * (z1 - z0) * (t ** 3 - t ** 4 / 2) - (1 - scale) * np.maximum(r - (z1 - z0), 0)
    r = np.linspace(-60, 60, 12001)
    g = np.where(r > 0, G(r), r)
    f = lambda P: np.stack([P[:, 0], P[:, 1], z1 - np.interp(z1 - P[:, 2], r, g)], 1)
    i = lambda P: np.stack([P[:, 0], P[:, 1], z1 - np.interp(z1 - P[:, 2], g, r)], 1)
    return f, i


def lens_leg(line, k, b, z1, z0):
    """packs the cells round a leg: line = [(x, y, z), ...] its middle from below upwards; full strength below z0, none above z1"""
    L = np.asarray(line, float)

    def f(P):
        P = P.copy()
        z = P[:, 2]
        cx, cy = np.interp(z, L[:, 2], L[:, 0]), np.interp(z, L[:, 2], L[:, 1])
        for s in (1, -1):
            dx, dy = P[:, 0] - cx, P[:, 1] - s * cy
            r = np.hypot(dx, dy) / b
            m = k * np.where(r < 1, 1 - r * r, 0) ** 2 * (1 - sstep(z, z0, z1))
            P[:, 0] -= dx * m
            P[:, 1] -= dy * m
        return P
    return f, lambda P: P


# ================================================================ the body
# factors: neck, barrel, chest, hips (widths), bone (thickness of the lower legs), head, muzzle, jowl, ears, hoof; amounts: crest (arched neck), croup (+ round, - sloping), withers, dish (Arab profile), roman (convex nose), fat, feather (hair on the feet)
PLAIN = dict(neck=1, barrel=1, chest=1, hips=1, bone=1, head=1, muzzle=1, jowl=1, ears=1, hoof=1, crest=0, croup=0, withers=0, dish=0, roman=0, fat=0, feather=0, size=1, mane="loose", tail="loose", shag=0)
BREEDS = dict(
    warmblood={}, thoroughbred=dict(neck=.94, barrel=.96, bone=.94, head=.97, withers=.4),
    arabian=dict(neck=.94, crest=.4, barrel=.98, bone=.92, head=.93, dish=1, muzzle=.86, jowl=1.05, croup=.35, ears=.86, hoof=.94, size=.94, tail="high"),
    andalusian=dict(neck=1.2, crest=.75, barrel=1.05, chest=1.08, hips=1.04, head=1.0, roman=.45, croup=-.1, fat=.35, size=.95, mane="long", tail="long"),
    barb=dict(neck=1.06, crest=.35, barrel=.98, bone=.97, roman=.6, croup=-.6, size=.91, tail="long"),
    akhalteke=dict(neck=.84, barrel=.9, bone=.88, head=.98, withers=.5, ears=1.1, size=.96, mane="short", tail="thin"),
    heavy=dict(neck=1.38, crest=.7, barrel=1.16, chest=1.18, hips=1.15, bone=1.34, head=1.08, roman=.7, croup=.4, fat=.8, feather=1, hoof=1.26, size=1.02),
    steppe=dict(neck=1.24, crest=.2, barrel=1.14, chest=1.05, hips=1.04, bone=1.16, head=1.17, jowl=1.05, withers=-.6, fat=.8, feather=.4, ears=.9, size=.84, mane="long", tail="long", shag=.6),
    mustang=dict(neck=1.04, barrel=1.03, bone=1.03, head=1.06, croup=-.35, withers=-.1, fat=.2, size=.88, mane="wild", tail="long"),
    mule=dict(neck=.86, crest=-.3, barrel=.98, chest=.92, hips=.9, bone=.93, head=1.1, roman=.45, withers=-.7, croup=-.35, ears=1.62, hoof=.84, size=.9, mane="roached", tail="mule"),
    donkey=dict(neck=.84, crest=-.4, barrel=1.02, chest=.88, hips=.84, bone=.86, head=1.26, muzzle=1.05, withers=-.9, croup=-.4, ears=1.95, hoof=.74, size=.72, mane="roached", tail="mule", shag=.5))


def bell(x, c, w):
    return np.exp(-((np.asarray(x, float) - c) / w) ** 2)


def trunk(s, o):
    R = np.array([(-6.85, 9.9, 10.5, .05, .5, 2, 2), (-6.6, 9.1, 11.2, .75, .5, 2, 2), (-6.2, 8.5, 11.7, 1.2, .5, 2.1, 2), (-5.5, 8.0, 12.05, 1.6, .5, 2.1, 2), (-4.5, 7.75, 12.35, 1.9, .5, 2.1, 2),
            (-3.5, 7.75, 12.5, 2.05, .5, 2.1, 2), (-2.5, 7.55, 12.42, 2.08, .5, 2.05, 2), (-1.5, 7.2, 12.22, 2.2, .48, 2, 2), (-.5, 6.92, 12.03, 2.32, .47, 1.95, 2.05), (.5, 6.72, 12.0, 2.3, .46, 1.9, 2.1),
            (1.3, 6.62, 12.25, 2.1, .45, 1.8, 2.1), (2.0, 6.62, 12.52, 1.9, .44, 1.65, 2.1), (2.8, 6.72, 12.6, 1.72, .42, 1.6, 2.1), (3.6, 6.95, 12.3, 1.6, .42, 1.7, 2.1), (4.4, 7.35, 11.6, 1.4, .42, 1.9, 2.1),
            (5.0, 7.9, 10.7, 1.05, .4, 2, 2), (5.3, 8.4, 9.9, .5, .5, 2, 2), (5.42, 9.0, 9.4, .05, .5, 2, 2)])
    t, b = R[:, 0], bell(R[:, 0], .2, 3.0)
    R[:, 3] *= 1 + (o["barrel"] - 1) * b + (o["chest"] - 1) * bell(t, 4, 1.7) + (o["hips"] - 1) * bell(t, -4.4, 2)
    R[:, 1] -= (o["barrel"] - 1) * 2.6 * b + o["fat"] * .18 * bell(t, -1.6, 1.6)
    R[:, 2] += o["croup"] * .28 * bell(t, -5.0, 1.4) + o["withers"] * .3 * bell(t, 2.6, 1.1)
    s.prof(R, "t lo hi w mid nt nb", k=.2)
    R = np.array([(-1.0, -1.6, .8, 1.0, .45, 1.7, 2), (0, -2.25, 1.15, 1.28, .42, 1.6, 2), (.6, -2.3, 1.26, 1.2, .42, 1.55, 2), (1.2, -2.12, 1.28, 1.08, .43, 1.5, 1.95), (2.0, -1.85, 1.29, .93, .45, 1.5, 1.95), (3.0, -1.56, 1.32, .77, .46, 1.5, 1.9), (4.0, -1.28, 1.36, .66, .47, 1.55, 1.9),
            (5.0, -1.02, 1.34, .58, .48, 1.6, 1.9), (5.6, -.86, 1.27, .54, .48, 1.7, 1.9), (6.3, -.6, 1.12, .5, .5, 1.8, 2), (7.0, -.3, .85, .42, .5, 2, 2), (7.4, .0, .55, .2, .5, 2, 2), (7.5, .2, .4, .05, .5, 2, 2)])
    t, n = R[:, 0], o["neck"]
    R[:, 3] *= 1 + (n - 1) * sstep(t, -.5, 1.5)
    R[:, 5] += max(0, n - 1) * .9
    R[:, 2] += o["crest"] * .42 * bell(t, 3.4, 2.0) + (n - 1) * .75 * bell(t, 2.6, 2.4)
    R[:, 1] -= (n - 1) * 1.1 * bell(t, 2.2, 2.6)
    s.prof(R, "t lo hi w mid nt nb", o=(3.2, 0, 10.9), a=(4.4, 0, 4.7), k=.6)


def legs(s, o):
    def leg(rows):
        R = np.array(rows)
        k = 1 + (o["bone"] - 1) * (1 - .6 * sstep(R[:, 0], 5.5, 8))
        c = (R[:, 1] + R[:, 2]) / 2
        R[:, 1], R[:, 2] = c + (R[:, 1] - c) * k, c + (R[:, 2] - c) * k
        R[:, 3:5] *= k[:, None]
        s.prof(R, "t lo hi w wi yc", a=(0, 0, 1), u=(1, 0, 0), k=.35)
    leg([(.45, 3.95, 4.80, .38, .36, .86), (.62, 3.92, 4.76, .37, .35, .865), (.95, 3.78, 4.45, .25, .24, .87), (1.25, 3.52, 4.24, .28, .27, .88), (1.48, 3.42, 4.20, .33, .31, .90), (1.8, 3.47, 4.13, .27, .25, .93), (2.3, 3.5, 4.1, .23, .22, .97), (3.3, 3.48, 4.1, .24, .23, 1.06),
            (3.85, 3.44, 4.2, .34, .34, 1.11), (4.35, 3.36, 4.27, .40, .40, 1.15), (4.75, 3.38, 4.22, .36, .36, 1.19), (5.3, 3.4, 4.24, .36, .36, 1.23), (6.0, 3.28, 4.38, .43, .41, 1.29), (6.7, 3.08, 4.5, .52, .48, 1.36), (7.4, 2.8, 4.55, .60, .56, 1.42), (8.4, 2.62, 4.6, .55, .6, 1.4), (9.2, 2.85, 4.4, .4, .5, 1.35), (10.0, 3.3, 3.9, .1, .1, 1.3)])
    leg([(.45, -5.2, -4.35, .37, .35, .93), (.62, -5.22, -4.38, .36, .34, .935), (1.0, -5.38, -4.70, .25, .24, .94), (1.35, -5.68, -4.95, .29, .28, .95), (1.62, -5.78, -5.0, .34, .32, .96), (1.95, -5.74, -5.1, .28, .27, .98), (2.5, -5.78, -5.2, .24, .23, 1.02), (3.5, -5.98, -5.36, .25, .24, 1.09),
            (4.2, -6.1, -5.38, .33, .33, 1.14), (4.75, -6.2, -5.28, .42, .42, 1.18), (5.2, -6.4, -5.05, .42, .42, 1.21), (5.65, -6.42, -4.65, .34, .36, 1.24), (6.1, -6.12, -4.2, .36, .36, 1.27), (6.7, -5.78, -3.45, .50, .46, 1.32), (7.3, -5.75, -2.75, .68, .6, 1.36), (7.9, -6.0, -2.35, .82, .75, 1.32), (8.6, -6.3, -2.25, .92, .85, 1.22), (9.5, -6.5, -2.5, .92, .88, 1.1), (10.4, -6.2, -2.9, .7, .7, 1.05), (11.2, -5.2, -3.9, .1, .1, 1.0)])


HEAD_O = np.array([8.45, 0, 16.66])                              # poll; the head is drawn in centimetres: x from the poll down the face, y left, z out of the forehead
HEAD_B = np.stack([(.665, 0, -.747), (0, 1, 0), (.747, 0, .665)], 1)
HEAD_B /= np.linalg.norm(HEAD_B, axis=0)
EYE = np.array([22.6, 7.7, -5.3])                               # middle of the eyeball
EN = np.array([.10, .95, .30]) / np.linalg.norm([.10, .95, .30])
EF = np.array([.98, -.08, .17])
EF = EF - EN * (EF @ EN)
EF /= np.linalg.norm(EF)                                        # from the outer to the inner corner
EU = np.cross(EF, EN) * (1 if np.cross(EF, EN)[2] > 0 else -1)


def headspace(p, k=1.0):
    """centimetres of the head frame -> horse frame; k: size of the head (breed)"""
    return HEAD_O + CM * k * (np.asarray(p, float) @ HEAD_B.T)


def skull(s, o):
    s.at(HEAD_O, HEAD_B, CM * o["head"])
    mz, jw = o["muzzle"], o["jowl"]
    # ---- brain case, forehead, nose
    R = np.array([(-4, -9, -3.5, 3.2, .5, 2, 2), (-1, -13, -.6, 5.0, .55, 2.2, 2), (4, -14, .5, 6.3, .6, 2.4, 2), (10, -14, 1.1, 7.4, .6, 2.6, 2), (16, -14, 1.2, 8.1, .6, 2.7, 2), (22, -14, .7, 8.0, .6, 2.8, 2), (27, -14.5, -.2, 7.1, .58, 2.9, 2),
            (33, -14.5, -1.2, 5.9, .55, 2.9, 2), (39, -14.2, -2.0, 5.1, .52, 2.8, 2), (45, -13.8, -2.8, 4.7, .5, 2.6, 2), (51, -13.2, -3.7, 4.5, .5, 2.4, 2), (56, -12.6, -4.9, 4.4, .5, 2.2, 2), (60.5, -12.0, -6.7, 3.7, .5, 2, 2), (63.6, -11.2, -9.2, 1.6, .5, 2, 2)])
    t = R[:, 0]
    R[:, 2] += o["dish"] * (.9 * bell(t, 15, 8) - 1.9 * bell(t, 39, 9)) + o["roman"] * 1.9 * bell(t, 40, 12)
    R[:, 3] *= 1 + (mz - 1) * sstep(t, 36, 54)
    s.prof(R, "t lo hi w mid nt nb", k=1)
    s.cap((4.6, 3.2, -3.6), (1.6, 4.3, .3), 2.7, 2.0, k=2.2)                                            # root of the ear
    # ---- jaw
    s.ell((15.3, 4.6, -15.6 * jw), (10.6 * jw, 2.6, 11.9 * jw), k=2.0, R=rot("x", 7))
    s.ell((16.8, 6.0, -14.4), (8.6, 2.2, 9.6), k=1.6, R=rot("x", 5))                                  # masseter
    s.cap((18, 4.2, -22.8), (47, 2.7, -14.0), 3.6, 2.2, k=2.4, flat=((0, 1, 0), .62))
    s.cut("cap", (6, 0, -26), (34, 0, -21.5), 2.4, 1.6, k=2.2)                                          # hollow between the jaw bones
    s.cut("cap", (34, 0, -21.5), (47, 0, -17.6), 1.6, .8, k=2.0)
    s.ell((38, 3.4, -12.4), (13, 2.6, 4.6), k=2.5)                                                      # cheek
    # ---- bones of the face
    s.cap((25.5, 7.2, -9.4), (39, 5.3, -10.0), .85, .45, k=1.5)                                        # facial crest
    s.cap((18.6, 8.2, -7.2), (10.5, 7.0, -7.8), 1.1, 1.1, k=2.2)                                         # cheek arch
    s.line([(16.4, 7.7, -3.4), (19.0, 8.3, -2.2), (22.4, 8.1, -1.7), (26.0, 6.9, -2.4)], [.8, 1.1, 1.1, .8], k=2.2)      # brow
    s.cut("ell", (14.0, 7.4, -1.8), (2.7, 1.6, 1.7), k=2.4)                                             # hollow over the eye
    s.cut("ell", (37, 6.1, -6.2), (8, .8, 1.5), k=2.0)
    s.cut("ell", (50.5, 5.1, -6.2), (4.2, .9, 1.5), k=1.8)                                             # behind the nostril
    # ---- muzzle
    s.ell((57.0, 0, -8.8), (7.2, 4.9 * mz, 4.7), k=1.8)
    s.ell((58.2, 3.2 * mz, -7.0), (3.9, 2.4, 3.4), k=1.2, R=rot("y", 28))                                     # nostril wings
    s.ell((60.2, 0, -10.2), (4.5, 3.9 * mz, 2.75), k=1.4)                                                     # upper lip
    s.ell((57.0, 0, -14.2), (6.0, 3.6 * mz, 2.1), k=.9)                                                     # lower lip
    s.ell((53.0, 0, -15.3), (3.3, 2.7, 2.0), k=1.4)                                                     # chin
    s.cut("line", [(50.6, 4.7, -12.7), (53.5, 4.5, -12.9), (57.5, 3.9, -12.85), (61.0, 2.4, -12.6), (62.4, 0, -12.5)], [.1, .14, .16, .16, .16], k=.25)      # mouth
    s.cut("ball", (50.2, 5.0, -12.8), .35, k=1.0)
    s.at(HEAD_O, HEAD_B @ np.diag([1, mz, 1]), CM * o["head"])
    s.cut("line", [(56.6, 4.9, -4.3), (58.6, 5.35, -4.6), (60.4, 5.2, -6.4), (60.9, 4.7, -8.6)], [.35, .8, 1.35, 1.05], k=.55)            # nostril, a comma open to the side
    s.cut("line", [(57.0, 4.0, -5.4), (58.8, 3.6, -6.6), (58.9, 3.2, -8.0)], [.4, .9, .8], k=.6)
    s.line([(56.0, 5.0, -5.6), (57.6, 5.35, -7.2), (59.4, 5.3, -8.9)], [.35, .5, .4], k=.6)                 # rim behind it
    s.at(HEAD_O, HEAD_B, CM * o["head"])
    # ---- eye: a shell for the lids, then the slit
    s.ell(EYE, (3.45, 3.1, 3.2), k=1.2)
    s.cut("line", [EYE + EF * -3.6 + EU * 1.0 + EN * 1.6, EYE + EU * 3.0 + EN * 1.7, EYE + EF * 3.2 + EU * 1.0 + EN * 1.2], [.06, .14, .06], k=.6)       # crease over the lid

    def slit(P):
        q = P - EYE
        f, u, n = q @ EF / 2.75, q @ EU, q @ EN
        t = np.clip(1 - f * f, 0, 1)
        d = np.maximum(np.maximum(u - 1.6 * t ** .62 - .05, -1.15 * t ** .8 - u), (np.abs(f) - 1) * 2)
        return np.maximum(d, .6 - n)
    O, B, k = s.O, s.B, s.S
    s.add(lambda P: slit((P - O) @ B / k) * k, k=.12 * CM, mode="cut", box=(s._p(EYE) - 3.7 * k, s._p(EYE) + 3.7 * k))
    s.at()


def muscles(s, o):
    # ---- shoulder and arm
    s.cap((2.2, .95, 11.7), (4.35, 1.45, 9.3), .55, .5, k=.5)                                           # in front of the shoulder blade's ridge
    s.cap((1.75, 1.15, 11.2), (3.9, 1.55, 9.2), .6, .55, k=.5)
    s.ell((4.62, 1.32, 8.95), (.5, .55, .62), k=.4)                                                     # point of the shoulder
    s.ell((2.75, 1.45, 8.75), (.78, .62, 1.45), k=.35, R=rot("y", 24))                                  # triceps
    s.ell((3.55, 1.6, 8.35), (.55, .48, .95), k=.3, R=rot("y", 38))
    s.ball((2.78, 1.5, 7.55), .3, k=.35)                                                                # elbow
    s.ell((4.55, .72, 8.3), (.72, .68, .95), k=.35, R=rot("y", 20))                                     # breast
    s.cut("cap", (5.6, 0, 9.4), (4.7, 0, 7.4), .16, .12, k=.4)
    s.cut("cap", (4.1, 2.02, 8.75), (3.0, 2.14, 9.55), .02, .02, k=.5)                                    # groove between arm and shoulder
    s.ell((4.2, 1.5, 6.75), (.34, .4, .85), k=.25, R=rot("y", 5))                                       # forearm
    s.ell((3.35, 1.48, 6.6), (.34, .38, .9), k=.25, R=rot("y", -10))
    s.cut("cap", (3.75, 1.98, 7.0), (3.75, 1.72, 5.5), .05, .03, k=.25)
    # ---- neck
    s.cap((4.5, 1.02, 10.1), (7.2, .42, 14.9), .36, .2, k=.7)                                           # long muscle to the jaw
    s.cut("cap", (5.45, .78, 10.5), (7.2, .5, 13.9), .05, .04, k=.5)                                   # throat groove
    s.cap((5.35, 0, 10.3), (7.2, 0, 14.1), .3, .22, k=.5)                                                # windpipe
    s.ell((4.7, .5, 13.0), (.8, .4, 1.6), k=.7, R=rot("y", 42))
    s.ell((7.22, .46, 15.35), (.36, .14, .2), k=.3, R=rot("y", 40))                                      # wing of the first neck bone
    if o["neck"] < 1.15:
        s.cut("cap", (3.05, 1.35, 12.0), (4.7, 1.32, 10.2), .05, .05, k=.6)                              # in front of the shoulder
    s.ell((2.9, .2, 12.35), (1.2, .3, .35), k=.6, R=rot("y", -8))                                       # withers
    # ---- barrel and flank
    if o["fat"]:
        s.ell((-2.2, 1.0, 10.2), (2.4, 1.3 * o["barrel"], 2.0), k=1.0)
    if o["fat"] < .6:
        s.cut("ell", (-2.35, 2.2 + .35 * o["fat"], 10.75), (.75, .34, .75), k=.9)                       # hollow of the flank
        s.ball((-2.85, 1.58, 11.5), .38, k=.6)                                                          # point of the hip
    s.cap((-2.5, 1.5, 8.35), (-1.5, 1.2, 7.75), .25, .12, k=.8)                                          # fold of the flank
    # ---- croup and thigh
    s.ell((-3.9, 1.05, 11.2), (1.55, .95, 1.15), k=.5, R=rot("y", 12))
    s.cap((-2.95, 1.6, 11.1), (-2.75, 1.62, 8.6), .28, .4, k=.8)                                         # front of the thigh
    s.ell((-4.4, 1.35, 9.5), (1.15, .88, 1.9), k=.5, R=rot("y", -14))                                    # big thigh muscle
    s.line([(-5.6, .75, 11.5), (-6.35, .85, 10.3), (-6.2, 1.0, 9.0), (-5.55, 1.22, 7.6)], [.42, .55, .55, .38], k=.45)      # rear edge
    s.cut("line", [(-5.35, 1.95, 10.9), (-5.75, 2.02, 9.6), (-5.35, 2.0, 8.2)], [.05, .06, .05], k=.45)
    s.cut("cap", (-7.2, 0, 11.0), (-6.4, 0, 8.4), .2, .35, k=.5)
    s.ball((-2.75, 1.5, 7.75), .42, k=.4)                                                               # stifle
    s.ell((-3.6, 1.5, 6.9), (.4, .36, .95), k=.3, R=rot("y", 42))                                       # gaskin
    s.ell((-4.75, 1.42, 6.95), (.5, .36, .85), k=.3, R=rot("y", 30))
    # ---- lower legs
    for x, y, z in ((4.12, 1.15, 4.35), ):
        s.box((x - .06, y, z), (.16, .3, .3), k=.18, round=.1)                                          # knee
    s.ell((3.4, 1.15, 4.6), (.14, .16, .22), k=.14)
    s.cut("cap", (3.72, 1.42, 3.7), (3.68, 1.16, 1.9), .05, .05, k=.12)                                  # between bone and sinew
    s.cut("cap", (3.72, .86, 3.7), (3.68, .72, 1.9), .05, .05, k=.12)
    s.cut("cap", (-5.72, 1.42, 4.2), (-5.52, 1.24, 2.2), .05, .05, k=.12)
    s.cut("cap", (-5.72, .86, 4.2), (-5.52, .78, 2.2), .05, .05, k=.12)
    s.cap((-6.32, 1.22, 5.75), (-6.12, 1.2, 4.9), .15, .16, k=.16)                                       # point of the hock
    s.cap((-6.2, 1.24, 5.95), (-5.75, 1.3, 6.9), .10, .14, k=.18)                                        # Achilles sinew
    s.cut("cap", (-5.72, 1.62, 5.75), (-5.35, 1.68, 6.45), .10, .10, k=.2)
    s.cut("cap", (-5.72, .92, 5.75), (-5.35, .95, 6.45), .10, .10, k=.2)
    s.ell((-5.55, 1.56, 5.05), (.26, .12, .22), k=.15)
    s.ell((-5.5, .86, 5.0), (.28, .13, .24), k=.15)


def flesh(o=None):
    """the horse as a distance field; o: factors, see PLAIN"""
    o = {**PLAIN, **(o or {})}
    s = Flesh()
    trunk(s, o)
    legs(s, o)
    muscles(s, o)
    s.line([(-5.8, 0, 11.35 + .1 * o["croup"]), (-6.35, 0, 11.5)], [.42, .30], k=.4)       # root of the tail
    skull(s, o)
    return s


LENSES = [lens_ball(headspace(EYE + EN * 2), .62, .5), lens_ball(headspace((57, 0, -9.5)), .45, .95), lens_end((3.2, 0, 10.9), (4.4, 0, 4.7), 3.7, 5.6, .42, (8.6, 0, 14.6)), lens_low(6.5, 4.0, .7),
          lens_leg([(4.35, .87, .4), (3.85, .9, 1.4), (3.8, .95, 2), (3.8, 1.15, 4.2), (3.82, 1.25, 5.5)], .4, 1.1, 5.8, 4.6), lens_leg([(-4.8, .93, .4), (-5.35, .95, 1.5), (-5.5, 1.0, 2.5), (-5.75, 1.18, 4.6), (-5.4, 1.25, 5.8)], .4, 1.1, 6.0, 4.9)]


# ================================================================ skin weights
def headlocal(P, k=1.0):
    """horse frame -> centimetres of the head frame"""
    return (P - HEAD_O) @ HEAD_B / CM / k


def limb_weights(P):
    """bone weights of points of the resting horse, drawn from the joints (before smoothing)"""
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    W = {}
    # ---- trunk: hips, loins, ribs
    pel, sp3 = 1 - sstep(x, -3.7, -1.2), sstep(x, -2.4, .2)
    mid = np.maximum(1 - pel - sp3, 0)
    T = dict(pelvis=pel, spine1=mid * .5, spine2=mid * .5, spine3=sp3)
    # ---- neck and head
    q1 = (x - 4.45) * .85 + (z - 11.7) * .527
    q2 = (x - 5.9) * .683 + (z - 13.3) * .73
    h = headlocal(P)
    f = np.interp(-h[:, 2], [0, 12, 20, 26, 34, 44], [0, 4, 6, 12, 25, 38])
    n1, n2, hd = sstep(q1, -1.15, 1.3), sstep(q2, -1.4, 1.3), sstep(h[:, 0] - f, -7, 1.5)
    hd = np.where(q2 < -.5, 0, hd)
    jaw = np.where(h[:, 0] > 49, sstep(-h[:, 2], 12.4, 12.9), sstep(-h[:, 2], 12, 21)) * sstep(h[:, 0], 8, 24)
    # ---- fore leg
    low = sstep(z, 8.3, 6.9)
    leg = np.maximum(low * sstep(y, .42, .85) * sstep(x, 1.7, 2.7), sstep(z, 6.6, 6.0))
    up = np.exp(-(((x - 3.35) * .85 + (z - 9.3) * .35) / 1.5) ** 2 - (((z - 9.3) * .8 - (x - 3.35) * .3) / 2.3) ** 2 * 1.2) * sstep(y, .55, 1.45) * .85
    F = np.maximum(leg, up)
    sc = sstep(z + (x - 4.1) * .35, 8.7, 10.1)
    el = sstep(z + (x - 3.5) * .25, 7.75, 6.55)
    ca = sstep(z, 4.62, 3.95)
    fe = sstep(z - (x - 3.85) * .5, 1.62, 1.12)
    to = sstep(z, .82, .62)
    # ---- hind leg
    H = np.maximum(sstep(z, 11.3, 8.3) * sstep(x + (z - 8) * .12, -1.75, -3.1) * sstep(y, .05, .75), sstep(z, 7.2, 6.5) * sstep(x, -2.2, -2.8))
    st = sstep((x + 3.24) * -.255 + (z - 7.47) * -.967, -.9, .8)
    ho = np.maximum(sstep((x + 5.83) * -.62 + (z - 5.06) * -.785, -.42, .42), sstep(np.hypot(x + 6.42, (z - 5.6) * .8), .55, .2))
    hf = sstep(z - (x + 5.44) * .5, 1.95, 1.4)
    ht = sstep(z, .85, .65)
    fore, hind = (x > 0) * F, (x <= 0) * H
    trunk = np.maximum(1 - fore - hind, 0)
    for b, w in T.items():
        W[b] = w * trunk * (1 - n1)
    W["neck1"], W["neck2"] = trunk * n1 * (1 - n2), trunk * n1 * n2 * (1 - hd)
    W["head"], W["jaw"] = trunk * n1 * n2 * hd * (1 - jaw), trunk * n1 * n2 * hd * jaw
    for s, side in ((1, "L"), (-1, "R")):
        m = P[:, 1] * s >= 0
        a, b = fore * m, hind * m
        W["scapula_F" + side], W["hip_F" + side] = a * sc * (1 - el), a * (1 - sc) * (1 - el)
        W["knee_F" + side], W["ankle_F" + side] = a * el * (1 - ca), a * el * ca * (1 - fe)
        W["ball_F" + side], W["toe_F" + side] = a * el * ca * fe * (1 - to), a * el * ca * fe * to
        W["hip_B" + side], W["knee_B" + side] = b * (1 - st), b * st * (1 - ho)
        W["ankle_B" + side], W["ball_B" + side], W["toe_B" + side] = b * st * ho * (1 - hf), b * st * ho * hf * (1 - ht), b * st * ho * hf * ht
    t = sstep(x, -6.2, -7.0) * sstep(z, 11.0, 11.4) * (np.abs(P[:, 1]) < .6)
    W = {k: v * (1 - t) for k, v in W.items()}
    W["tail1"] = t
    return {"skin_" + k: v for k, v in W.items()}


def neighbours(p):
    """edges of a part as two arrays"""
    nx = p.lv.copy()
    nx[:-1] = p.lv[1:]
    nx[p.fs[1:] - 1] = p.lv[p.fs[:-1]]
    e = np.unique(np.sort(np.stack([p.lv, nx], 1), 1), axis=0)
    return e[:, 0], e[:, 1]


def smooth_weights(p, w, rounds=24, keep=None):
    """spreads the weights over neighbouring points; keep: 0..1 per point, 1 = stays as it is"""
    names = list(w)
    W = np.stack([w[n] for n in names], 1).astype(np.float32)
    a, b = neighbours(p)
    n = len(p.v)
    i, j = np.concatenate([a, b]), np.concatenate([b, a])
    o = np.argsort(i, kind="stable")
    i, j = i[o], j[o]
    cnt = np.bincount(i, minlength=n)
    st = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    k = .5 * (1 - (0 if keep is None else keep))
    k = np.broadcast_to(np.asarray(k, np.float32).reshape(-1, 1), (n, 1))
    for _ in range(rounds):
        W = W * (1 - k) + k * np.add.reduceat(W[j], st, axis=0) / cnt[:, None]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    return {m: W[:, c].astype(float) for c, m in enumerate(names)}


# ================================================================ ears, eyes, hooves, hair
def rim_grid(P, t, hem=0.0, mat="wool", uv=None):
    """a sheet over a grid of points (rows, columns, 3) with a rounded edge of thickness t; hem > 0: the underside is only built that far in, 0: full second layer"""
    P = np.asarray(P, float)
    r, c = P.shape[:2]
    a, b = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = np.cross(b, a)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    t = np.broadcast_to(np.asarray(t, float), (r, c))[..., None]
    top = grid(P, mat=mat, uv=uv)
    if uv is None:
        du, dv = np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0), np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
        uv = np.stack(np.meshgrid(np.r_[0, np.cumsum(du)], np.r_[0, np.cumsum(dv)]), -1)
    i = np.r_[np.zeros(c - 1, int), np.arange(r - 1), np.full(c - 1, r - 1), np.arange(r - 1, 0, -1)]
    j = np.r_[np.arange(c - 1), np.full(r - 1, c - 1), np.arange(c - 1, 0, -1), np.zeros(r - 1, int)]
    a, b = a / np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-9), b / np.maximum(np.linalg.norm(b, axis=2, keepdims=True), 1e-9)
    out = a * np.where(np.arange(r) == 0, -1, np.where(np.arange(r) == r - 1, 1, 0))[:, None, None] + b * np.where(np.arange(c) == 0, -1, np.where(np.arange(c) == c - 1, 1, 0))[None, :, None]
    out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-9)
    e, n, o, th, u = P[i, j], N[i, j], out[i, j], t[i, j], uv[i, j]
    R = [e, e + o * th * .35 - n * th * .3, e + o * th * .3 - n * th * .75, e - n * th]
    if hem:
        R.append(e - n * th - o * hem)
    R = np.array(R)
    U = np.repeat(np.concatenate([u, u[:1]])[None], len(R), 0)
    parts = [top, grid(R, wrap=True, mat=mat, uv=U, flip=True)]
    if not hem:
        parts.append(grid(P - N * t, mat=mat, uv=uv, flip=True))
    return join(parts)


def ear(length=17.5, width=7.6, tip=1.0, mat="coat"):
    """left ear in centimetres: root at the origin, +Z along the ear, open towards +X"""
    n, m = 12, 13
    u = np.linspace(0, 1, n) ** .9
    hw = np.interp(u, [0, .1, .22, .38, .6, .8, .93, 1], [2.5, 2.9, 3.45, 3.8, 3.2, 1.9, .8, .12]) * width / 7.6
    op = np.radians(np.interp(u, [0, .08, .2, .4, .65, 1], [4, 18, 48, 76, 92, 100]))
    dp = np.interp(u, [0, .2, .5, 1], [1.0, 1.0, .85, .7])
    f = np.linspace(0, 1, m)
    a = op[:, None] + (2 * np.pi - 2 * op[:, None]) * f
    x, y = np.cos(a) * (hw * dp)[:, None], np.sin(a) * hw[:, None]
    lip = np.exp(-(np.minimum(f, 1 - f) / .09) ** 2) * (hw * .16)[:, None]                              # rims curl outwards a little
    x += lip
    x += (1.1 * np.sin(u * np.pi * .9) - .2 + 1.7 * tip * u ** 3)[:, None]
    y -= (tip * 1.5 * u ** 2.6 - .5 * np.sin(u * np.pi))[:, None]
    P = np.stack([x, y, np.repeat((u * length)[:, None], m, 1)], -1)
    P[:, :, 2] -= (np.abs(f - .5) * 2) ** 3 * 1.2 * np.exp(-(u[:, None] / .2) ** 2)
    p = rim_grid(P, np.repeat(np.interp(u, [0, .5, 1], [.55, .4, .15])[:, None], m, 1), mat=mat)
    inn = np.zeros(len(p.v))
    inn[len(p.v) - n * m:] = 1
    p.at["inner"] = inn
    return p


def eyeball(r=2.5, seg=16):
    """centimetres, looking along +Z; attribute ev = place on the ball (x along the slit)"""
    p = ball(r, "eye", seg).bend(lambda v: v + np.c_[0 * v[:, :2], .26 * np.exp(-(np.hypot(v[:, 0], v[:, 1]) / 1.75) ** 4) * (v[:, 2] > 0)])
    p.at["ev"] = p.v / r
    return p


def hoof(front=True, shod=True, mat="hoof", shoe="iron #6d655c wear=.6 rough=.42"):
    """hoof in units: middle of the sole at the origin, toe to +X"""
    n = 28
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    wide = 1.0 if front else .9
    back = np.where(c < 0, .82 + .10 * np.abs(s), 1)                                                     # flatter behind
    G = np.stack([.50 * c * back, .505 * s * wide * np.where(c < -.5, 1 - .25 * (-c - .5), 1), 0 * a], 1)
    hz = np.interp(c, [-1, -.4, 1], [.30, .40, .63])
    C = np.stack([.385 * c * back - .235, .395 * s * wide, hz], 1)
    rows = []
    for t in (0, .03, .2, .45, .7, .9, .97, 1.0, 1.03):
        q = G * (1 - t) + C * t
        q[:, 2] = hz * min(t, 1)
        k = 1 + .012 * math.sin(t * 40) * (0 < t < .95) - (.03 if t == 0 else 0) + (.025 if .9 <= t <= 1 else 0) - (.12 if t > 1 else 0)
        m = q.mean(0) * (1, 0, 0)
        rows.append(m * (1, 1, 0) + (q - m * (1, 1, 0)) * (k, k, 1))
    wall = grid(np.array(rows), wrap=True, mat=mat)
    sole = grid(np.array([G * (.99, .99, 1), G * (.80, .80, 1) + (0, 0, .015), G * (.72, .72, 1) + (0, 0, .075), G * (.02, .02, 1) + (-.02, 0, .11)]), wrap=True, mat="horn #4b4036 rough=.85", flip=True)
    frog = plate([(-.40, -.17), (-.36, -.2), (.16, -.015), (.16, .015), (-.36, .2), (-.40, .17), (-.36, .03), (-.1, 0), (-.36, -.03)], .09, "horn #3a322b rough=.9", plane="xy", bevel=.02).move(0, 0, .06)
    bulbs = join([ball(1, "bareskin", 10, (.13, .15, .17)).move(-.42, y, .30) for y in (-.11, .11)])
    out = [wall, sole, frog, bulbs]
    if shod:
        k = np.radians(np.linspace(-146, 146, 23))
        L = np.stack([.455 * np.cos(k) * np.where(np.cos(k) < 0, .93, 1), .455 * np.sin(k) * wide, np.full(23, -.035)], 1)
        w = np.interp(np.abs(np.degrees(k)), [0, 100, 146], [.085, .075, .055])
        out.append(sweep(L, [(-1, -.035), (1, -.035), (1, .02), (.9, .035), (-.9, .035), (-1, .02)], shoe, up=(0, 0, 1), scale=np.stack([w, np.ones(23)], 1)))
        out += [box(.09, .09, .05, shoe).move(L[i, 0], L[i, 1], -.075) for i in (1, 21)]
        for q in (-95, -72, -50, 50, 72, 95):                                                           # nail ends on the wall
            r = math.radians(q)
            i = int(round(q % 360 / 360 * n)) % n
            v = rows[2][i]
            out.append(box(.02, .035, .02, shoe).rot("z", q).move(*(v + np.array([math.cos(r), math.sin(r), 0]) * .008)))
    return join(out).move(0, 0, .07 if shod else 0)


def locks(P, w, flat=.3, mat="mane", up=None, tint=None, tip=.12, shape=None):
    """locks of hair: arched ribbons that taper to a point. P: (locks, points, 3); w: width of each lock; up: where the arch bulges to, as P or one vector; flat: height of the arch; shape: widths along the lock (rows of place 0-1, width)"""
    P = np.asarray(P, float)
    n, m = P.shape[:2]
    T = unit(np.gradient(P, axis=1))
    U = np.broadcast_to(np.asarray((0, 1, 0) if up is None else up, float), P.shape)
    S = unit(np.cross(U, T))
    N = np.cross(T, S)
    t = np.linspace(0, 1, m)
    sh = np.array(shape or [(0, .55), (.12, .85), (.45, 1), (.8, .66), (1, tip)])
    w = np.broadcast_to(np.asarray(w, float), (n,))[:, None] * np.interp(t, sh[:, 0], sh[:, 1])
    x, y = np.array([-.5, 0, .5]), np.array([-.5, .5, -.5]) * flat
    Q = P[:, :, None] + S[:, :, None] * x[:, None] * w[:, :, None, None] + N[:, :, None] * y[:, None] * w[:, :, None, None]
    i, j, l = [z.ravel() for z in np.meshgrid(np.arange(n), np.arange(m - 1), np.arange(2), indexing="ij")]
    o = lambda b, c: (i * m + b) * 3 + c
    F = np.stack([o(j, l), o(j, l + 1), o(j + 1, l + 1), o(j + 1, l)], 1)
    s = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    ru = (np.arange(n) * .377) % 7
    uv = np.stack([np.stack([s[i, a], ru[i] + (l + b) * w[i, a] * .5], 1) for a, b in ((j, 0), (j, 1), (j + 1, 1), (j + 1, 0))], 1)
    p = Part(Q.reshape(-1, 3), F, uv=uv.reshape(-1, 2), mat=mat)
    if tint is not None:
        p.at["tint"] = np.repeat(np.asarray(tint, float).reshape(n, -1) * np.ones((1, 3)), m * 3, 0)
    return p


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ================================================================ coat colours
# base, belly (lighter underside), points (lower legs), mane (two tones), skin (muzzle and eyelids), dapples 0-1, roan 0-1 (white hairs), hoof
COATS = dict(
    bay=dict(base="#5f361d", belly="#7f5231", points="#15100e", mane=("#0f0b09", "#2a1c14"), dapple=.12),
    brightbay=dict(base="#7a4522", belly="#99683d", points="#17110e", mane=("#100d0c", "#2a1d16"), dapple=.10),
    darkbay=dict(base="#3b2214", belly="#5f3b22", points="#0f0c0b", mane=("#0d0b0a", "#1d1613"), dapple=.15),
    chestnut=dict(base="#733c1e", belly="#94603a", points="#673519", mane=("#54301a", "#94623a"), dapple=.08),
    liver=dict(base="#4a2616", belly="#68402a", points="#3d1f13", mane=("#3c2014", "#6b4329"), dapple=.1),
    black=dict(base="#191412", belly="#2b211c", points="#0e0c0b", mane=("#0b0a0a", "#1c1816"), dapple=.06),
    grey=dict(base="#8d8b88", belly="#bcb9b3", points="#403e3e", mane=("#3f3d3c", "#a8a49d"), dapple=.8),
    darkgrey=dict(base="#5d5b5b", belly="#8b8987", points="#2a2828", mane=("#2b2929", "#8f8c88"), dapple=1.0),
    white=dict(base="#d8d2c6", belly="#e3ded3", points="#c4bcae", mane=("#d3ccbd", "#efeae0"), dapple=.12),
    palomino=dict(base="#a97f48", belly="#c8a470", points="#a07742", mane=("#cdb88f", "#eee3c9"), dapple=.2),
    dun=dict(base="#957850", belly="#b99b70", points="#1f1712", mane=("#17110e", "#3a2a1d"), dapple=.05, stripe=1),
    grullo=dict(base="#77706a", belly="#96908a", points="#1b1817", mane=("#151211", "#38322e"), dapple=.05, stripe=1),
    roan=dict(base="#5c3325", belly="#7c5444", points="#2a1a15", mane=("#2a1a16", "#6d4538"), dapple=.05, roan=.34),
    blueroan=dict(base="#4a4a4d", belly="#6d6c6e", points="#131213", mane=("#141314", "#38363a"), dapple=.05, roan=.32),
    cream=dict(base="#d9c39a", belly="#e8d8b8", points="#cfb78c", mane=("#ddcfae", "#f1e8d2"), dapple=.1, skin="#b98c78"))
SOCK = dict(coronet=.95, pastern=1.35, half=2.3, sock=3.1, stocking=4.35, high=5.4)
FACE = dict(star=[(17.5, 0), (19.5, 1.9), (21.5, 2.3), (24, 1.2), (26, 0)], strip=[(20, 0), (22, .9), (40, .7), (54, .8), (56, 0)], blaze=[(13, 0), (16, 2.2), (22, 3.2), (32, 2.2), (46, 2.0), (56, 2.8), (60, 2.4), (62, 0)],
            snip=[(56.5, 0), (58.5, 1.4), (62, 1.6), (64, 0)], bald=[(6, 0), (10, 5.0), (20, 7.0), (30, 6.2), (45, 6.4), (56, 7.0), (66, 7.0)])


def blobs(P, seed, n, size, lo, hi):
    """soft random field of n round clouds, about -1 .. 1"""
    r = np.random.default_rng(seed)
    c = r.uniform(lo, hi, (n, 3))
    s = r.uniform(.6, 1.3, n) * size
    f = np.zeros(len(P))
    for a, b, g in zip(c, s, np.where(np.arange(n) % 2, 1, -1)):
        f += g * np.exp(-((P - a) ** 2).sum(1) / b ** 2)
    return f


def paint_coat(p, face="", legs="", patches="", seed=1, k=1.0):
    """marks of a coat as fields on the points of the resting body: white (> 0 = white hair), points, bare, shade.
    face: words of FACE; legs: "FL:sock HR:stocking" with F/H fore/hind, L/R (or "all:sock"), words of SOCK; patches: tobiano, overo, leopard, blanket"""
    P, N = p.v, p.normals()
    h = headlocal(P, k)
    x, y, z = P.T
    on = (x > 7.6) & (z > 11.6)                                 # the head
    white = np.full(len(P), -1.0)
    front = np.where(h[:, 0] > 5, h[:, 2] + np.interp(h[:, 0], [0, 22, 40, 56, 64], [5, 5, 6, 8, 13]), -9)     # > 0 on the front of the face
    wob = blobs(P, seed + 5, 40, .35, (8, -1, 12.5), (12, 1, 17)) * .9
    for k in face.split():
        t = np.array(FACE[k], float)
        o = 1.2 * math.sin(seed * 2.3) if k in ("strip", "snip") else 0
        w = np.interp(h[:, 0], t[:, 0], t[:, 1], left=-6, right=-6) - np.abs(h[:, 1] - o) + wob * (1.2 if k != "bald" else 2)
        white = np.where(on, np.maximum(white, np.minimum(w, front * .8) * CM), white)
    for k in legs.split():
        a, b = k.split(":")
        top = SOCK[b] if b in SOCK else float(b)
        m = np.ones(len(P), bool) if a == "all" else ((x > 0) == (a[0] == "F")) & ((y > 0) == (a[1] == "L"))
        e = top + .12 * np.sin(np.arctan2(y - np.sign(y), x) * 2 + seed + sum(map(ord, a))) - z
        white = np.where(m, np.maximum(white, e), white)
    if patches:
        f = blobs(P * (1, .8, 1), seed, 46, 2.1, (-7, -2.4, 4), (9, 2.4, 17))
        if "tobiano" in patches:                                # white over the back and on the legs, dark head
            f = f * .75 + .45 * np.exp(-((z - 11.6) / 1.8) ** 2) - 1.6 * sstep(x, 6.3, 8) + 1.6 * sstep(z, 6.4, 4.5) - .12
        elif "overo" in patches:                                # white on the sides, dark back and legs
            f = f * .9 - 1.1 * np.exp(-((z - 12.4) / 1.0) ** 2) - 1.4 * sstep(z, 6.3, 4.8) + .15 - .7 * sstep(x, 6.5, 8)
        elif "blanket" in patches:
            f = 1.5 * sstep(x, -.6, -3.2) * sstep(z, 7.2, 9.2) - .8 + f * .35
        elif "leopard" in patches:
            f = np.ones(len(P)) - 1.3 * sstep(z, 5.5, 3)
        white = np.maximum(white, f * .8)
    p.at["white"] = np.clip(white, -1, 1)
    p.at["points"] = np.clip(np.where(x > 0, sstep(z, 5.6, 4.1), sstep(z, 6.4, 4.5)) + on * .75 * sstep(h[:, 0], 50, 60) * sstep(-h[:, 2], 0, 4), 0, 1)
    ed = np.linalg.norm(h * (1, 0, 1) + np.abs(h) * (0, 1, 0) - EYE, axis=1)
    lips = np.exp(-((-h[:, 2] - 12.7) / 1.6) ** 2) * sstep(h[:, 0], 49, 52)
    p.at["bare"] = on * np.clip(sstep(h[:, 0], 52.5, 59.5) * .85 + lips + sstep(ed, 4.3, 3.3), 0, 1)
    down = sstep(-N[:, 2], -.15, .75) * sstep(z, 5.5, 7)
    p.at["shade"] = np.clip(down - .55 * sstep(N[:, 2], .45, .95), -1, 1)
    p.at["legs"] = np.clip(sstep(z, 8, 6), 0, 1)
    return p


def coat_mat(name, o):
    """glossy short hair; reads the fields of paint_coat"""
    n = mat.Net(name)
    c = lambda k, d=None: mat.rgb(o.get(k, d))
    A = lambda k: n.attr(k, "Fac")
    base, belly, pts, skin = c("base"), c("belly"), c("points"), c("skin", "#2a2220")
    big, mid, fine = n.noise(.45, 4, .55), n.noise(2.6, 5, .6), n.noise(11, 4, .7)
    col = n.mix(n.ramp(big, .3, .7), mat.shade(base, .82), mat.shade(base, 1.14))
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .4, .75), .22), col, mat.shade(base, .62))
    sh = A("shade")
    col = n.mix(n.math("MULTIPLY", n.math("MAXIMUM", sh, 0), .8), col, belly)
    col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", sh, -1, clamp=True), .5), col, mat.shade(base, .55))
    d = o.get("dapple", 0)
    if d:                                                       # light spots with a dark net between them
        v = n.math("ADD", n.voronoi(1.65, n.rest(1, 3), "F1", 0, .7), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(6, 3, .6), .5), .22))
        w = n.math("MULTIPLY", n.ramp(n.noise(.35, 2, .5, seed=7), .28, .55), n.math("SUBTRACT", 1, A("legs"), clamp=True))
        light = mat.toward(mat.shade(belly, 1.25), (.75, .74, .72), .25 if d > .4 else 0)
        col = n.mix(n.math("MULTIPLY", n.ramp(v, .46, .2), n.math("MULTIPLY", w, min(1, d) * .66)), col, light)
        col = n.mix(n.math("MULTIPLY", n.ramp(v, .44, .62), n.math("MULTIPLY", w, d * .75)), col, mat.shade(base, .5))
    if o.get("roan"):
        r = n.math("MULTIPLY", n.ramp(n.noise(1, 3, .7, vec=n.rest((14, 34, 34))), .4, .66), o["roan"])
        col = n.mix(n.math("MULTIPLY", r, n.math("SUBTRACT", 1, A("points"), clamp=True)), col, (.62, .58, .55))
    if o.get("stripe"):
        X = n.put("ShaderNodeSeparateXYZ", None, 1, Vector=n.attr("rest"))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", X), .16, .08), n.ramp(sh, -.1, -.4)), col, pts)
    pt = n.ramp(n.math("ADD", A("points"), n.math("MULTIPLY", n.math("SUBTRACT", mid, .5), .5)), .25, .75)
    col = n.mix(pt, col, pts)
    if o.get("spots"):
        v = n.voronoi(1.15, n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.rest(1, 5), i1=n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(), Scale=1.4), Scale=.45)))
        spot = n.ramp(n.math("ADD", v, n.math("MULTIPLY", n.noise(1.0, 2), .3)), .40, .36)
    wh = n.math("ADD", A("white"), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(5, 4, .65), .5), .16))
    wh = n.ramp(wh, -.02, .03)
    wcol = n.mix(n.ramp(mid, .3, .7), mat.rgb("#cfc6b8"), mat.rgb("#ebe5da"))
    if o.get("spots"):
        wcol = n.mix(spot, wcol, mat.shade(base, .8))
    col = n.mix(wh, col, wcol)
    bare = n.ramp(n.math("ADD", A("bare"), n.math("MULTIPLY", n.math("SUBTRACT", fine, .5), .4)), .2, .85)
    col = n.mix(n.math("MULTIPLY", bare, .9), col, n.mix(n.math("MULTIPLY", wh, .75), skin, mat.rgb("#a8786a")))
    col = n.mix(n.math("MULTIPLY", n.ramp(A("cav"), .04, .5), .45), col, mat.shade(base, .25))
    col = mat.grime(n, col, o.get("dirt", .25), tone=o.get("mud", "#6d5a44"))
    st = n.mix(A("legs"), n.noise(1.0, 3, .6, vec=n.rest((2.6, 13, 13), 11)), n.noise(1.0, 3, .6, vec=n.rest((13, 13, 2.6), 12)))        # streaks of the short coat
    col = n.mix(n.math("MULTIPLY", n.ramp(st, .52, .78), .30), col, mat.shade(base, .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(st, .46, .2), .16), col, mat.shade(base, 1.55))
    hb = n.noise(1.0, 3, .6, vec=n.rest((5, 22, 22)))                                                    # lie of the hair
    hl = n.noise(1.0, 3, .6, vec=n.rest((22, 22, 5)))
    hair = n.mix(A("legs"), hb, hl)
    nm = n.bump(hair, o.get("coarse", .4), .025)
    nm = n.bump(st, .22, .04, nm)
    nm = n.bump(n.noise(1.3, 3, .5), .10, .12, nm)
    ro = n.math("ADD", o.get("rough", .50), n.math("MULTIPLY", n.math("SUBTRACT", mid, .5), .16))
    ro = n.math("ADD", ro, n.math("MULTIPLY", bare, .12))
    return n.finish(col, ro, 0, nm, Specular_IOR_Level=.34, Sheen_Weight=.18, Sheen_Roughness=.4, Sheen_Tint=mat.toward(belly, (.8, .75, .7), .3), Coat_Weight=.05, Coat_Roughness=.35)


def hair_mat(name, a, b, rough=.5):
    """mane and tail: streaks between two tones"""
    n = mat.Net(name)
    a, b = mat.rgb(a), mat.rgb(b)
    st = n.noise(1.0, 4, .65, vec=n.uv((.35, 26)))
    lo = n.noise(1.0, 2, .5, vec=n.uv((.12, 4)))
    col = n.mix(n.math("ADD", n.math("MULTIPLY", n.ramp(st, .3, .72), .65), n.math("MULTIPLY", n.ramp(lo, .35, .7), .45), clamp=True), mat.shade(a, .7), b)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .3), .5), col, mat.shade(a, .4))
    return n.finish(col, n.math("ADD", rough - .08, n.math("MULTIPLY", st, .2)), 0, n.bump(st, .55, .03), Specular_IOR_Level=.32, Sheen_Weight=.1, Sheen_Tint=mat.toward(b, (.7, .6, .5), .3))


def hoof_mat(name, c="#3a322c", light=None):
    n = mat.Net(name)
    c = mat.rgb(c)
    g = n.noise(1, 4, .6, vec=n.rest((18, 18, 1.2)))
    r = n.wave(2.2, n.rest((.3, .3, 6)), "Z", 1.0)
    col = n.mix(n.ramp(g, .3, .7), mat.shade(c, .7), mat.shade(c, 1.45))
    z = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("rest"))
    col = n.mix(n.math("MULTIPLY", n.ramp(z, .35, .0), .45), col, mat.rgb("#8d7a62"))
    return n.finish(col, .48, 0, n.bump(n.math("ADD", n.math("MULTIPLY", g, .5), n.math("MULTIPLY", r, .5)), .25, .02), Specular_IOR_Level=.45)


def eye_mat(name, c="#2a1509"):
    """dark eye with a lying pupil"""
    n = mat.Net(name)
    c = mat.rgb(c)
    v = n.attr("ev")
    s = [n.put("ShaderNodeSeparateXYZ", None, i, Vector=v) for i in range(3)]
    r = n.math("SQRT", n.math("ADD", n.math("POWER", s[0], 2), n.math("POWER", s[1], 2)))
    pu = n.math("SQRT", n.math("ADD", n.math("POWER", n.math("DIVIDE", s[0], .40), 2), n.math("POWER", n.math("DIVIDE", s[1], .17), 2)))
    col = n.mix(n.ramp(n.noise(9, 3, .7, vec=v), .3, .7), mat.shade(c, .55), mat.shade(c, 1.7))
    col = n.mix(n.ramp(pu, 1.12, .9), col, (.004, .005, .008))
    col = n.mix(n.ramp(r, .66, .76), col, mat.rgb("#1b120d"))
    col = n.mix(n.ramp(r, .84, .95), col, mat.rgb("#8f7f72"))
    return n.finish(col, .10, 0, None, tint=False, Specular_IOR_Level=.6, Coat_Weight=1.0, Coat_Roughness=.02)


# ================================================================ helpers on a distance field
def slope(s, P, e=.03):
    """direction straight out of the body at the points P"""
    P = np.asarray(P, float)
    g = np.zeros_like(P)
    for k in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        g += s(P + e * np.array(k))[:, None] * np.array(k, float)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def snap(s, P, off=0.0, rounds=5):
    """the nearest points of the body's skin, off above it"""
    P = np.array(P, float).reshape(-1, 3)
    for _ in range(rounds):
        P += slope(s, P) * np.clip(off - s(P), -.6, .6)[:, None]
    return P


def ray(s, P, D, far=8.0, off=0.0):
    """from points inside the body along D to where they come out"""
    P, D = np.asarray(P, float).reshape(-1, 3), np.asarray(D, float)
    D = np.broadcast_to(D / np.linalg.norm(D, axis=-1, keepdims=True), P.shape)
    lo, hi = np.zeros(len(P)), np.zeros(len(P))
    for r in np.linspace(.1, far, 60):                                                                  # the last way out
        ins = s(P + D * r) < off
        lo = np.where(ins, r, lo)
    hi = lo + far / 59
    for _ in range(12):
        m = (lo + hi) / 2
        ins = s(P + D * m[:, None]) < off
        lo, hi = np.where(ins, m, lo), np.where(ins, hi, m)
    return P + D * hi[:, None]


class Field:
    """a distance field stored on a grid: hundreds of times faster than the Sculpt it was made from. Symmetric bodies store one half"""

    def __init__(self, D, lo, h, sym=True):
        self.D, self.lo, self.h, self.sym = D, np.asarray(lo, float), h, sym

    @classmethod
    def of(cls, s, h=.11, pad=1.6, sym=True):
        lo, hi = s.lo - pad, s.hi + pad
        if sym:
            lo[1] = -h
        k = 4
        n = (np.ceil((hi - lo) / (h * k)).astype(int) + 1)
        ax = [lo[i] + np.arange(n[i]) * h * k for i in range(3)]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        C = np.concatenate([s(q) for q in np.array_split(G, max(1, len(G) // 3000))]).reshape(n)
        c = cls(C.astype(np.float32), lo, h * k, sym)
        m = (n - 1) * k + 1
        ax = [lo[i] + np.arange(m[i]) * h for i in range(3)]
        D = np.empty(tuple(m), np.float32)
        b = 16
        for i in range(0, m[0], b):
            for j in range(0, m[1], b):
                for l in range(0, m[2], b):
                    P = np.stack(np.meshgrid(ax[0][i:i + b], ax[1][j:j + b], ax[2][l:l + b], indexing="ij"), -1)
                    q = P.reshape(-1, 3)
                    d = c(q)
                    near = np.abs(d) < 1.1
                    if near.any():
                        d[near] = s(q[near])
                    D[i:i + b, j:j + b, l:l + b] = d.reshape(P.shape[:3])
        return cls(D, lo, h, sym)

    def __call__(self, P):
        P = np.asarray(P, float)
        if self.sym:
            P = np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1)
        u = (P - self.lo) / self.h
        c = np.clip(u, 0, np.array(self.D.shape) - 1.001)
        far = np.linalg.norm(u - c, axis=1) * self.h
        i = c.astype(int)
        f = c - i
        D, (x, y, z) = self.D, i.T
        a, b, e = f.T
        return ((D[x, y, z] * (1 - e) + D[x, y, z + 1] * e) * (1 - b) + (D[x, y + 1, z] * (1 - e) + D[x, y + 1, z + 1] * e) * b) * (1 - a) + \
            ((D[x + 1, y, z] * (1 - e) + D[x + 1, y, z + 1] * e) * (1 - b) + (D[x + 1, y + 1, z] * (1 - e) + D[x + 1, y + 1, z + 1] * e) * b) * a + far


class Wear(Field):
    """what was laid on so far (cloth, straps) as something solid for the things that come later: negative under its outer side"""

    def __init__(self, body, far=1.5):
        lo = body.lo.copy()
        n = np.array(body.D.shape)
        if body.sym:
            n[1] = 2 * n[1] - 3
            lo[1] = -(body.D.shape[1] - 2) * body.h
        super().__init__(np.full(tuple(n), far, np.float32), lo, body.h, False)

    def add(self, P, t, deep=5):
        """P: grid of points as for sheet(), t: height of its outer side over P"""
        a, b = np.gradient(P, axis=0), np.gradient(P, axis=1)
        N = unit(np.cross(b, a)).reshape(-1, 3)
        V = P.reshape(-1, 3)
        gap = max(np.percentile(np.linalg.norm(a, axis=2), 95), np.percentile(np.linalg.norm(b, axis=2), 95)) * .75
        h = self.h
        c0 = np.maximum(np.floor((V.min(0) - self.lo) / h).astype(int) - deep - 1, 0)
        c1 = np.minimum(np.ceil((V.max(0) - self.lo) / h).astype(int) + deep + 2, self.D.shape)
        n = c1 - c0
        lo = self.lo + c0 * h
        best, who = np.full(n.prod(), 1e9), np.zeros(n.prod(), int)
        base = np.rint((V - lo) / h).astype(int)
        k = np.arange(-deep, deep + 1)
        for o in np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3):
            if o @ o > deep * deep + 1:
                continue
            c = np.clip(base + o, 0, n - 1)
            e = ((lo + c * h - V) ** 2).sum(1)
            j = np.ravel_multi_index(c.T, n)
            np.minimum.at(best, j, e)
            m = e <= best[j] + 1e-12
            who[j[m]] = np.nonzero(m)[0]
        r = np.stack(np.unravel_index(np.arange(n.prod()), n), 1) * h + lo - V[who]
        up = (r * N[who]).sum(1)
        side = np.sqrt(np.maximum((r * r).sum(1) - up * up, 0))
        d = np.where(best < 1e8, np.maximum(up - t, side - gap), 9).reshape(n)
        q = tuple(slice(i, j) for i, j in zip(c0, c1))
        self.D[q] = np.minimum(self.D[q], d)
        return self


# ================================================================ mane and tail
def hang(s, roots, D, length, n=9, lift=.05, stiff=.6, sway=.1, seed=0, down=(0, 0, -1)):
    """hair that starts at roots in the directions D and falls by its weight, resting on the body s. -> (number, n, 3)"""
    r = np.random.default_rng(seed)
    p, d = np.array(roots, float), unit(D)
    m = len(p)
    step = (np.broadcast_to(length, (m,)) / (n - 1))[:, None]
    lift, stiff = np.broadcast_to(lift, (m,)), np.broadcast_to(stiff, (m,))[:, None]
    wob = r.normal(size=(m, 3)) * sway
    out = [p]
    for i in range(1, n):
        wob = wob * .7 + r.normal(size=(m, 3)) * sway * .5
        d = unit(d * stiff + np.asarray(down, float) * (1 - stiff) + wob)
        q = p + d * step
        for _ in range(2):
            e = lift - s(q)
            q = q + slope(s, q) * np.maximum(e, 0)[:, None]
        d = unit(q - p)
        p = p + d * step
        out.append(p)
    return np.stack(out, 1)


def clump(P, size=5, pull=.6, seed=0):
    """neighbouring hairs run together towards their tips"""
    n, m = P.shape[:2]
    g = np.arange(n) // size
    c = np.stack([np.bincount(g, P[:, j, k]) / np.bincount(g) for j in range(m) for k in range(3)], 1).reshape(-1, m, 3)
    t = np.linspace(0, 1, m) ** 1.4 * pull
    return P + (c[g] - P) * t[None, :, None]


NECK_O, NECK_A = np.array([3.2, 0, 10.9]), unit((4.4, 0, 4.7))
NECK_U = np.array([-NECK_A[2], 0, NECK_A[0]])


def crest(s, t0=.2, t1=7.35, n=60):
    """points along the top of the neck from the withers to the poll"""
    t = np.linspace(t0, t1, n)
    return ray(s, NECK_O + NECK_A * t[:, None], NECK_U, 3.0)


def make_mane(m, style="loose", side=-1, length=None, seed=3, ribbon="silk #8a1c1c"):
    """style: loose, long, short, wild, roached, plaited, none. side: -1 falls to the horse's right"""
    if style == "none":
        return None
    r = np.random.default_rng(seed)
    s = m.s
    C = crest(s)
    L = length or dict(loose=3.0, long=5.2, short=1.6, wild=3.6, roached=.52, plaited=1.0)[style]
    if style == "plaited":
        out = []
        for i, k in enumerate(np.linspace(6, len(C) - 5, 19).round().astype(int)):
            q = hang(s, C[k:k + 1] + (0, side * .06, -.03), [(0, side, .5)], L * r.uniform(.9, 1.1), 7, .09, .5, .02, seed + i)[0]
            out.append(braid(path(q, 14), np.interp(np.linspace(0, 1, 14), [0, .2, 1], [.10, .22, .12]), 3, .20, None, "mane", 5))
            out.append(tube(np.stack([q[-1] + (q[-1] - q[-2]) * .1, q[-1] + (q[-1] - q[-2]) * .6]), .085, 8, ribbon))
        q = hang(s, C + (0, side * .02, -.05), np.tile([0, side * .8, .6], (len(C), 1)), .5, 5, .03, .5, .03, seed)
        out.append(locks(q, .3, .35, up=slope(s, q.reshape(-1, 3)).reshape(q.shape), tip=.8))
        p = join(out)
        p.at.pop("tint", None)
        return p
    if style == "roached":
        n = 150
        t = np.linspace(4, len(C) - 3, n)
        q = np.stack([np.interp(t, np.arange(len(C)), C[:, j]) for j in range(3)], 1) + np.c_[np.zeros(n), r.uniform(-.09, .09, n), np.full(n, -.05)]
        d = unit(NECK_U + r.normal(size=(n, 3)) * .10)
        P = q[:, None] + d[:, None] * (np.linspace(0, 1, 4)[None, :, None] * (L * r.uniform(.85, 1.1, n) * np.interp(t / len(C), [0, .12, .9, 1], [.4, 1, 1, .6]))[:, None, None])
        return locks(P, r.uniform(.13, .2, n), .7, up=np.array([0, 1.0, 0]), tint=r.uniform(-.25, .25, n), tip=.35)
    n = dict(loose=300, long=320, short=280, wild=340)[style]
    t = np.sort(r.uniform(3, len(C) - 1, n))
    q = np.stack([np.interp(t, np.arange(len(C)), C[:, j]) for j in range(3)], 1)
    row = r.uniform(-1, 1, n)
    fine = r.random(n) > .42                                    # broad locks below, fine ones over them
    sd = np.full(n, float(side)) if style != "wild" else np.where(r.random(n) < .72, side, -side)
    q += np.c_[np.zeros(n), row * .11, np.full(n, -.06) - row ** 2 * .02]
    up = NECK_U * np.where(fine, .75, .35)[:, None] + np.c_[r.normal(size=n) * .12, sd * r.uniform(.7, 1.3, n), r.normal(size=n) * .08]
    ln = L * r.uniform(.72, 1.08, n) * np.interp(t / len(C), [0, .1, .3, .9, 1], [.45, .7, 1, 1, .8])
    P = hang(s, q, up, ln, 7, np.where(fine, r.uniform(.07, .17, n), r.uniform(.03, .08, n)), .5 if style != "short" else .7, np.where(fine, .10, .06)[:, None] * (1 if style != "wild" else 2), seed)
    P = clump(P, 6, .4)
    N = slope(s, P.reshape(-1, 3)).reshape(P.shape)
    w = np.where(fine, r.uniform(.07, .17, n), r.uniform(.3, .5, n))
    a = locks(P, w, .22, shape=[(0, .3), (.1, .7), (.4, 1), (.8, .62), (1, .1)], up=N, tint=np.where(fine, r.uniform(-.3, .35, n), r.uniform(-.35, .05, n)))
    # forelock
    n = 56 if style != "short" else 40
    k = m.o["head"]
    q = np.array([headspace((x, y, z), k) for x, y, z in zip(r.uniform(-1.5, 3.5, n), r.uniform(-2.6, 2.6, n), np.full(n, -.6))])
    q = snap(s, q, -.05)
    P = hang(s, q, HEAD_B[:, 0] * .8 + HEAD_B[:, 2] * .7 + r.normal(size=(n, 3)) * .18, r.uniform(1.4, 2.5, n) * (.6 if style == "short" else 1.25 if style == "long" else 1), 7, r.uniform(.03, .14, n), .66, .10, seed + 1)
    P = clump(P, 4, .5)
    b = locks(P, np.where(r.random(n) < .4, r.uniform(.2, .3, n), r.uniform(.06, .13, n)), .25, up=slope(s, P.reshape(-1, 3)).reshape(P.shape), tint=r.uniform(-.28, .3, n))
    return a + b


TAIL_J = [-5.82, -7.44, -10.18, -13.46, -16.24]


def tail_weights(P):
    x = P[:, 0]
    S = [sstep(x, -5.8, -6.9)] + [sstep(x, j + .9, j - .9) for j in TAIL_J[1:]] + [np.zeros(len(x))]
    return {"skin_pelvis": 1 - S[0], **{"skin_tail%d" % (i + 1): S[i] - S[i + 1] for i in range(5)}}


def make_tail(m, style="loose", length=None, seed=5, ribbon="silk #8a1c1c"):
    """style: loose, long, short, thin, banged (cut square), docked, high (carried up), tied (bound with a ribbon), mule, plaited, none. length from the root in units"""
    if style == "none":
        return None
    r = np.random.default_rng(seed)
    L = length or dict(loose=9.4, long=11.2, short=6.5, thin=8.4, banged=7.6, docked=3.0, high=9.8, tied=8.6, mule=8.0, plaited=8.8)[style]
    x0, x1 = -5.95, -6.4 - L
    fat = dict(thin=.62, mule=.6, long=1.1, docked=.8).get(style, 1)
    e = lambda x: fat * np.interp((x0 - x) / (x0 - x1), [0, .06, .13, .24, .42, .62, .82, 1], [.34, .38, .46, .64, .78, .74, .5, .3 if style in ("banged", "docked") else .1])
    if style == "mule":
        e = lambda x: np.interp((x0 - x) / (x0 - x1), [0, .2, .4, .62, .85, 1], [.2, .17, .2, .42, .34, .1])
    if style == "tied":
        e0 = e
        e = lambda x: e0(x) * (1 - .66 * bell(x, -9.1, .55))
    z = lambda x: 11.42 + .36 * sstep(x, -6.0, -7.1) + .12 * sstep(x, -7, -11) + (.55 * bell(x, -8.4, 1.5) if style == "high" else 0)
    n = dict(thin=170, mule=130, docked=190, long=290).get(style, 260)
    m2 = 9
    out = []
    if style == "plaited":
        q = np.array([(x, 0, z(x)) for x in np.linspace(-6.9, x1 + 1.2, 60)])
        out += [braid(q, np.interp(np.linspace(0, 1, 60), [0, .1, .6, 1], [.4, .66, .5, .24]), 3, .62, None, "mane", 8), tube([q[-3], q[-1] + (-.2, 0, 0)], .15, 10, ribbon)]
        x0, n = x1 + 1.3, 40
    t = np.linspace(0, 1, m2)
    phi, rho = r.uniform(0, 2 * np.pi, n), np.sqrt(r.uniform(.25, 1, n))
    rx = x0 + .1 - r.random(n) ** 1.3 * (2.9 if style not in ("mule", "docked") else 3.4 if style == "mule" else 1.2) * (style != "plaited")
    if style == "mule":
        rx = np.where(r.random(n) < .3, rx, r.uniform(-10.6, -8.2, n))
    end = x1 + (r.uniform(-.05, .05, n) if style in ("banged", "docked") else r.uniform(0, 1, n) ** 1.6 * L * .42)
    if style == "plaited":
        end = x1 - r.uniform(0, .6, n)
    x = rx[:, None] + (np.minimum(end, rx - .8) - rx)[:, None] * t
    R = .16 + .16 * bell(x, -6.2, .5) + (rho[:, None] * e(x) - .2) * sstep(t, 0, .3)
    a = phi[:, None] + np.sin(t * r.uniform(1.5, 4, n)[:, None] + r.uniform(0, 6, n)[:, None]) * r.uniform(.1, .45, n)[:, None]
    wav = r.normal(size=(n, 1)) * .10 * np.sin(t * 7 + r.uniform(0, 6, (n, 1))) * t
    P = np.stack([x, np.sin(a) * R * .82 + wav, z(x) + np.cos(a) * R], -1)
    o = np.argsort(phi)
    P = clump(P[o], 6, .4 if style not in ("banged", "docked") else .1)
    c = np.stack([x[o], 0 * x, z(x[o])], -1)
    w = np.where(r.random(n) < .4, r.uniform(.3, .5, n), r.uniform(.07, .17, n))
    out.append(locks(P, w, .28, up=unit(P - c + 1e-3), tint=r.uniform(-.3, .3, n), tip=.6 if style in ("banged", "docked") else .1))
    k = np.linspace(-6.2, x1 + (.15 if style in ("banged", "docked") else L * .3), 16)
    if style != "plaited":
        out.append(tube(np.stack([k, 0 * k, z(k)], 1), np.maximum(np.minimum(e(k) * .62, .24 + .5 * sstep(k, -7.4, -9.4)), .05), 10, "mane"))
    if style == "tied":
        k = np.linspace(-8.75, -9.45, 5)
        out += [tube(ring(20, float(e(v)) * 1.08)[:, [0, 0, 1]] * (0, 1, 1) + np.c_[np.full(20, v) , np.zeros(20), np.full(20, z(v))] + np.c_[np.zeros(20), ring(20, float(e(v)) * 1.08)[:, 0], np.zeros(20)] * 0, .085, 6, ribbon, closed=True) for v in k]
        for sg in (-1, 1):
            q = path([(-9.1, sg * .2, 12.1), (-9.4, sg * .55, 12.5), (-10.2, sg * .7, 12.55), (-11.2, sg * .62, 12.5)], 12)
            out.append(rim_grid(np.stack([q + (0, .13 * v, .1 * v * sg) for v in (-1, 0, 1)], 1), .02, mat=ribbon))
    p = join(out)
    if "tint" not in p.at:
        p.at["tint"] = np.zeros((len(p.v), 3))
    p.w = tail_weights(p.v)
    return p


def feathers(m, amount=.15, seed=9):
    """long hair at the back of the fetlocks; amount 1 = heavy horse, .15 = the small tuft every horse has"""
    r = np.random.default_rng(seed)
    out = []
    for x, y, z in ((3.7, .89, 1.42), (-5.55, .95, 1.6)):
        n = int(14 + 90 * amount)
        sp = .5 + 2.2 * min(1, amount * 1.2)
        a = np.pi + r.uniform(-sp, sp, n)
        q = np.stack([x + np.cos(a) * .2, y + np.sin(a) * .2, z + r.uniform(-.35, .1 + 1.3 * amount, n)], 1)
        q = snap(m.s, q, -.02)
        P = hang(m.s, q, slope(m.s, q) + (0, 0, -.5), r.uniform(.2, .36, n) + r.uniform(.5, 1.05, n) * amount, 5, r.uniform(.015, .04 + .06 * amount, n), .35, .06, seed)
        out.append(locks(clump(P, 4, .5), r.uniform(.05, .12, n), .35, "fetlock", up=slope(m.s, P.reshape(-1, 3)).reshape(P.shape)))
    return join(out).both()


# ================================================================ materials of the tack
# Straps and cloths carry the fields hem (distance from their edge) and run (way along the edge from the nearest corner); cloths also cl = (along the back, from the spine, 0). So seams and borders stay crisp on a coarse mesh
def fresh(fn):
    """beveled parts leave empty materials of the same name in the file; this swaps them for the real one"""
    def make(name):
        import bpy
        old = bpy.data.materials.get(name)
        if old:
            old.name = "old"
        m = fn(name)
        if old:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    return make


def named(kind, args, fn):
    n = "%s.%s" % (kind, hashlib.md5(repr(args).encode()).hexdigest()[:8])
    if n not in mat.DEFINED:
        mat.define(n, fresh(fn))
    return n


def hide(c="#4a2c18", stitch=None, wear=.4, rough=.45, line=.034, studs=None, dirt=.2):
    """strap and saddle leather. stitch: colour of a seam along the edge at the distance line; studs: colour of small nail heads along the edge"""
    def make(name):
        n = mat.Net(name)
        b = mat.rgb(c)
        a, g = n.noise(1.6, 4, .6), n.noise(30, 3, .6)
        col = n.mix(n.ramp(a, .3, .7), mat.shade(b, .72), mat.shade(b, 1.2))
        hem, run = n.attr("hem", "Fac"), n.attr("run", "Fac")
        col = n.mix(n.math("MULTIPLY", n.ramp(hem, .035, .0), .55), col, mat.shade(b, .35))
        w = n.math("MULTIPLY", n.ramp(n.math("ADD", n.attr("edge", "Fac"), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(5, 4, .7), .5), .7)), .25, .75), wear)
        col = n.mix(w, col, mat.toward(mat.shade(b, 2.1), (.45, .33, .22), .35))
        col = mat.grime(n, col, dirt)
        h = n.math("MULTIPLY", g, .3)
        gr = n.math("ABSOLUTE", n.math("SUBTRACT", hem, line))
        ro = n.math("ADD", rough, n.math("MULTIPLY", n.math("SUBTRACT", a, .5), .25))
        if stitch:
            d = n.ramp(n.math("PINGPONG", run, .034), .008, .014)
            m = n.math("MULTIPLY", n.ramp(gr, .008, .004), d)
            col = n.mix(n.math("MULTIPLY", n.ramp(gr, .022, .006), .5), col, mat.shade(b, .35))
            col = n.mix(m, col, mat.rgb(stitch))
            h = n.math("ADD", h, n.math("SUBTRACT", n.math("MULTIPLY", m, .7), n.math("MULTIPLY", n.ramp(gr, .025, .006), .5)))
        me = 0
        if studs:
            u = n.math("SUBTRACT", n.math("PINGPONG", run, .07), .035)
            r = n.math("SQRT", n.math("ADD", n.math("POWER", u, 2), n.math("POWER", n.math("SUBTRACT", hem, line * 1.4), 2)))
            me = n.ramp(r, .026, .020)
            col, ro = n.mix(me, col, mat.rgb(studs)), n.mix(me, ro, .3)
            h = n.math("ADD", h, n.math("MULTIPLY", n.ramp(r, .028, .0), 1.2))
        return n.finish(col, ro, me, n.bump(h, .35, .02), Specular_IOR_Level=.4)
    return named("hide", (c, stitch, wear, rough, line, studs, dirt), make)


def pick(n, x, cols):
    """x 0-1 chooses one of the colours"""
    out = mat.rgb(cols[0])
    for i, c in enumerate(cols[1:], 1):
        out = n.mix(n.math("GREATER_THAN", x, i / len(cols)), out, mat.rgb(c))
    return out


def cloth_pattern(n, p, base):
    """figure of a cloth. p = dict(kind, colours, size): stripes (across the back), bands (along it), checks, plaid, diamonds, chevron, zigzag, kilim, patchwork, flowers, stars, dots, leopard, tiger, tribal"""
    k, z = p["kind"], p.get("size", .6)
    cols = p.get("colours", ["#c9b27a", "#7a1f1f"])
    v = n.attr("cl")
    wob = n.math("MULTIPLY", n.math("SUBTRACT", n.noise(4, 2, .5), .5), p.get("rough", .04) * z)
    X = n.math("ADD", n.put("ShaderNodeSeparateXYZ", None, 0, Vector=v), wob)
    S = n.math("ADD", n.math("ABSOLUTE", n.put("ShaderNodeSeparateXYZ", None, 1, Vector=v)), wob)
    M = lambda *a, **q: n.math(*a, **q)
    fl = lambda x: M("FLOOR", x)
    fr = lambda x: M("FRACT", x)
    if k in ("stripes", "bands"):
        t = fr(M("DIVIDE", X if k == "stripes" else S, z * len(cols)))
        return pick(n, t, cols)
    if k in ("checks", "plaid"):
        a, b = fr(M("DIVIDE", X, z * 2)), fr(M("DIVIDE", S, z * 2))
        if k == "plaid":
            c = n.mix(M("MULTIPLY", M("LESS_THAN", a, .45), .6), base, mat.rgb(cols[0]))
            c = n.mix(M("MULTIPLY", M("LESS_THAN", b, .45), .6), c, mat.rgb(cols[0]))
            for q in (a, b):
                c = n.mix(M("LESS_THAN", M("ABSOLUTE", M("SUBTRACT", q, .72)), .03), c, mat.rgb(cols[-1]))
            return c
        e = M("ABSOLUTE", M("SUBTRACT", M("GREATER_THAN", a, .5), M("GREATER_THAN", b, .5)))
        return n.mix(e, mat.rgb(cols[0]), mat.rgb(cols[-1]))
    if k in ("diamonds", "kilim", "tribal"):
        a, b = M("PINGPONG", X, z), M("PINGPONG", S, z)
        if k != "diamonds":                                     # stepped edges
            q = z / (6 if k == "kilim" else 4)
            a, b = M("MULTIPLY", fl(M("DIVIDE", a, q)), q), M("MULTIPLY", fl(M("DIVIDE", b, q)), q)
        d = M("DIVIDE", M("ADD", a, b), 2 * z)
        return n.mix(M("LESS_THAN", d, .5), pick(n, fr(M("MULTIPLY", d, 2)), cols[::-1]), pick(n, fr(M("MULTIPLY", d, 2)), cols))
    if k in ("chevron", "zigzag"):
        a = M("ADD", S, M("MULTIPLY", M("PINGPONG", X, z * .8), 1.0))
        t = fr(M("DIVIDE", a, z * len(cols)))
        return pick(n, t, cols) if k == "chevron" else n.mix(M("LESS_THAN", t, .3), base, mat.rgb(cols[0]))
    if k == "patchwork":
        c = n.put("ShaderNodeCombineXYZ", None, 0, X=fl(M("DIVIDE", X, z)), Y=fl(M("DIVIDE", S, z)), Z=M("GREATER_THAN", n.put("ShaderNodeSeparateXYZ", None, 1, Vector=v), 0))
        r = n.put("ShaderNodeTexWhiteNoise", None, 0, Vector=c)
        a, b = M("PINGPONG", X, z / 2), M("PINGPONG", S, z / 2)
        seam = M("MINIMUM", a, b)
        out = pick(n, r, cols)
        return n.mix(n.ramp(seam, .05, .02), out, mat.shade(base, .35))
    if k in ("flowers", "stars", "dots"):
        g = n.put("ShaderNodeCombineXYZ", None, 0, X=M("DIVIDE", X, z), Y=M("ADD", M("DIVIDE", S, z), M("MULTIPLY", fl(M("DIVIDE", X, z)), .5)), Z=0)
        s2 = [n.put("ShaderNodeSeparateXYZ", None, i, Vector=g) for i in (0, 1)]
        a, b = [M("SUBTRACT", fr(q), .5) for q in s2]
        r, an = M("SQRT", M("ADD", M("MULTIPLY", a, a), M("MULTIPLY", b, b))), M("ARCTAN2", b, a)
        pet = {"flowers": 6, "stars": 5, "dots": 0}[k]
        rim = M("ADD", .26, M("MULTIPLY", M("COSINE", M("MULTIPLY", an, pet)), .09 if pet else 0)) if k != "stars" else M("ADD", .2, M("MULTIPLY", M("ABSOLUTE", M("COSINE", M("MULTIPLY", an, 2.5))), .16))
        out = n.mix(n.ramp(M("SUBTRACT", rim, r), .0, .02), base, mat.rgb(cols[0]))
        out = n.mix(n.ramp(r, .10, .08), out, mat.rgb(cols[-1]))
        if k == "flowers":                                      # tendrils between them
            t = n.wave(.9, g, "DIAGONAL", 6.0)
            out = n.mix(M("MULTIPLY", n.ramp(M("ABSOLUTE", M("SUBTRACT", t, .5)), .09, .04), n.ramp(M("SUBTRACT", r, rim), .02, .05)), out, mat.shade(mat.rgb(cols[min(1, len(cols) - 1)]), .8))
        return out
    if k == "leopard":
        d = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.rest(1 / z), i1=n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(), Scale=3.0 / z), Scale=.35))
        f1 = n.voronoi(1.0, d)
        ring_ = M("MULTIPLY", n.ramp(f1, .20, .26), n.ramp(f1, .47, .40))
        gap = n.ramp(n.noise(3.2 / z, 2, .5, seed=4), .38, .46)
        out = n.mix(n.ramp(f1, .5, .15), mat.rgb(cols[0]), mat.shade(mat.rgb(cols[0]), .62))
        return n.mix(M("MULTIPLY", ring_, gap), out, mat.rgb(cols[-1]))
    if k == "tiger":
        q = n.put("ShaderNodeCombineXYZ", None, 0, X=M("DIVIDE", X, z), Y=M("DIVIDE", S, z * 5), Z=0)
        t = n.wave(.5, q, "X", 3.5, detail=3)
        return n.mix(n.ramp(M("ADD", t, M("MULTIPLY", n.noise(1.2, 2), .4)), .92, 1.02), mat.rgb(cols[0]), mat.rgb(cols[-1]))
    raise ValueError("unknown cloth pattern '%s'" % k)


PITCH = {}                                                      # width of the teeth of a fabric, by its name
WEAVE = dict(wool=(.88, .25, 26, .35), felt=(.95, .2, 14, .4), cotton=(.85, .1, 34, .3), linen=(.85, .08, 28, .4), silk=(.38, .5, 40, .12), velvet=(.75, .8, 30, .15), canvas=(.88, .06, 20, .5), fleece=(.95, .5, 5, 1.0), fur=(.7, .5, 9, .5))


def fabric(c="#23305a", kind="wool", border=(), teeth=None, pattern=None, quilt=None, dirt=.25, wear=.2, hemline=True):
    """cloth of blankets and shabraques. kind: WEAVE; border: [(from, to, colour), ...] bands measured from the edge in units; teeth: (from, depth, width, colour) saw-tooth border;
    pattern: dict for cloth_pattern; quilt: dict(size=, shape="square"|"diamond"|"lines", thread=colour)"""
    def make(name):
        n = mat.Net(name)
        ro, sh, wv, bu = WEAVE[kind]
        b = mat.rgb(c)
        M = n.math
        col = cloth_pattern(n, pattern, b) if pattern else b
        hem, run = n.attr("hem", "Fac"), n.attr("run", "Fac")
        jit = M("MULTIPLY", M("SUBTRACT", n.noise(9, 2, .5), .5), .02)
        hm = M("ADD", hem, jit)
        me = 0
        if teeth:
            a, d, w, tc = teeth
            col = n.mix(n.ramp(M("SUBTRACT", M("ADD", a, M("MULTIPLY", M("DIVIDE", M("PINGPONG", run, w / 2), w / 2), d)), hm), -.004, .004), col, mat.rgb(tc))
        for a, z, bc in border:
            g = str(bc).startswith("gold") or str(bc).startswith("silver")
            on = M("MULTIPLY", n.ramp(hm, a - .004, a + .004), n.ramp(hm, z + .004, z - .004))
            col = n.mix(on, col, mat.rgb({"gold": "#b8893a", "silver": "#b9b6ac"}.get(bc, bc)))
            if g:
                me = M("ADD", me, M("MULTIPLY", on, .7))
        v = n.attr("cl")
        h = M("MULTIPLY", M("ADD", n.wave(wv, v, "X", .6), n.wave(wv, v, "Y", .6)), .25)
        if kind in ("fleece", "fur"):
            h = M("ADD", h, n.noise(9 if kind == "fleece" else 5, 5, .7))
            col = n.mix(M("MULTIPLY", n.ramp(n.noise(7, 4, .7), .35, .7), .5), col, mat.shade(b, .5) if not pattern else mat.rgb("#1a130d"))
        if quilt:
            z = quilt.get("size", .5)
            X, S = [n.put("ShaderNodeSeparateXYZ", None, i, Vector=v) for i in (0, 1)]
            if quilt.get("shape") == "diamond":
                X, S = M("MULTIPLY", M("ADD", X, S), .707), M("MULTIPLY", M("SUBTRACT", X, S), .707)
            d = M("PINGPONG", S, z / 2) if quilt.get("shape") == "lines" else M("MINIMUM", M("PINGPONG", X, z / 2), M("PINGPONG", S, z / 2))
            puff = n.ramp(d, 0, z * .42)
            h = M("ADD", h, M("MULTIPLY", puff, 3.0))
            col = n.mix(M("MULTIPLY", n.ramp(d, .05, .0), .55), col, mat.shade(b, .3))
            if quilt.get("thread"):
                col = n.mix(M("MULTIPLY", n.ramp(d, .012, .006), n.ramp(M("PINGPONG", M("ADD", X, S), .05), .012, .02)), col, mat.rgb(quilt["thread"]))
        if hemline:
            g = M("ABSOLUTE", M("SUBTRACT", hem, .055))
            h = M("SUBTRACT", h, M("MULTIPLY", n.ramp(g, .014, .004), .8))
        var = n.noise(1.1, 4, .6)
        col = n.put("ShaderNodeMix", {"data_type": "RGBA", "blend_type": "MULTIPLY"}, 2, i0=M("MULTIPLY", n.ramp(var, .65, .3), .35), i6=col, i7=(.55, .5, .45, 1))
        fade = M("MULTIPLY", n.ramp(M("ADD", n.attr("edge", "Fac"), M("MULTIPLY", M("SUBTRACT", n.noise(4, 3, .7), .5), .8)), .4, .9), wear)
        col = n.mix(fade, col, mat.toward(b, (.75, .7, .62), .45))
        col = mat.grime(n, col, dirt)
        return n.finish(col, M("ADD", M("MULTIPLY", me, -.35), ro) if me != 0 else ro, me, n.bump(h, bu * (1.6 if quilt else 1), .03 if not quilt else .05), Sheen_Weight=sh, Sheen_Roughness=.4, Sheen_Tint=mat.toward(b, (.85, .82, .78), .4), Specular_IOR_Level=.25)
    return named("fabric", (c, kind, border, teeth, pattern and sorted(pattern.items(), key=str), quilt and sorted(quilt.items(), key=str), dirt, wear, hemline), make)


# ================================================================ straps, cloths, small hardware
def band(P, N, w, t=.045, mat="leather #4a2c18", both=False, closed=False, taper=None):
    """flat strap along P whose outside looks along N; w: width (or one per point); both: also an underside; taper: (start, end) length of the pointed ends"""
    P, N = np.asarray(P, float), unit(N)
    n = len(P)
    T = unit(np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0) - np.roll(P, 1, 0))
    S = unit(np.cross(N, T))
    N = np.cross(T, S)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    w = np.broadcast_to(np.asarray(w, float), (n,)).copy()
    h = np.minimum(L, L[-1] - L) if not closed else np.full(n, 9.0)
    if taper:
        w *= np.minimum(1, np.sqrt(np.clip(np.minimum(L / max(taper[0], 1e-3) if taper[0] else 1e3, (L[-1] - L) / max(taper[1], 1e-3) if taper[1] else 1e3), .04, 1)))
    b = min(t * .5, w.max() * .2)
    prof = [(-1, 0, 0, 0), (-1, 0, .6, 0), (-1, 1, 1, .7), (0, 0, 1.08, 0), (1, -1, 1, .7), (1, 0, .6, 0), (1, 0, 0, 0)]                      # side, inset, height
    if both:
        prof.append((0, 0, -.02, 0))
    Q = np.stack([P + S * (a * w / 2 + e * b)[:, None] + N * (z * t) for a, e, z, _ in prof], 1)
    p = grid(Q[:, ::-1], wrap=both, wrap_rows=closed, mat=mat)
    a = np.abs(Q - P[:, None]) 
    side = np.abs(((Q - P[:, None]) * S[:, None]).sum(2))
    hem = np.minimum(w[:, None] / 2 - side, h[:, None])
    p.at["hem"] = hem[:, ::-1].ravel()
    p.at["run"] = np.repeat(L[:, None], len(prof), 1)[:, ::-1].ravel()
    return p


def wire_ring(r=.16, t=.028, mat="steel", oval=1.0, seg=20):
    """ring in the xz plane"""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    return tube(np.stack([np.cos(a) * r * oval, 0 * a, np.sin(a) * r], 1), t, 6, mat, closed=True)


def buckle(w=.24, l=None, t=.024, mat="brass", keeper="leather #4a2c18"):
    """buckle lying in the xy plane, tongue along +X; for a strap of width w"""
    l = l or w * .95
    a = ring(20, 1, k=5)
    f = tube(np.c_[a[:, 0] * l / 2, a[:, 1] * (w / 2 + t * 1.6), np.zeros(20)], t, 6, mat, closed=True)
    return f + tube([(-l / 2, 0, t), (0, 0, t * 1.9), (l / 2 + t, 0, t * 1.1)], t * .7, 5, mat) + box(w * .3, w + .05, t * 1.6, keeper, bevel=.008).move(l * 1.1, 0, t * .5)


def boss(r=.14, h=.06, mat="brass", rim=True, petals=0, seg=20):
    """round ornament lying in the xy plane"""
    p = lathe([(r, 0), (r, h * .25), (r * .86, h * .45), (r * .72, h * .38), (r * .55, h * .8), (r * .25, h), (.0, h * 1.04)] if rim else [(r, 0), (r * .92, h * .45), (r * .6, h * .85), (.0, h)], seg, mat)
    if petals:
        p = p.bend(lambda v: v * np.c_[np.repeat((1 + .13 * np.cos(np.arctan2(v[:, 1], v[:, 0]) * petals) * (np.hypot(v[:, 0], v[:, 1]) > r * .5))[:, None], 2, 1), np.ones(len(v))])
    return p


def heart(r=.3, mat="brass"):
    """heart-shaped ornament of a breast strap, in the xy plane, its point along +X"""
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    o = np.c_[-(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)), 16 * np.sin(a) ** 3] / 16 * r
    return plate(o, .05, mat, plane="xy", bevel=.018) + plate(o * .72, .05, mat, plane="xy", bevel=.015).move(0, 0, .03) + ball(r * .16, mat, 10, (1, 1, .6)).move(0, 0, .06)


def mail(c="#8d9095", under="#2a221c", size=.16, wear=.3, rough=.38):
    """chain mail as a material for cloth(): rows of rings"""
    def make(name):
        n = mat.Net(name)
        M = n.math
        v = n.attr("cl")
        X, S = [M("DIVIDE", n.put("ShaderNodeSeparateXYZ", None, i, Vector=v), size) for i in (0, 1)]
        h = 0
        for dx, dy in ((0, 0), (.5, .5)):
            a, b = M("SUBTRACT", M("FRACT", M("ADD", X, dx)), .5), M("SUBTRACT", M("FRACT", M("ADD", S, dy)), .5)
            r = M("SQRT", M("ADD", M("MULTIPLY", a, a), M("MULTIPLY", M("MULTIPLY", b, b), 1.5)))
            q = M("MULTIPLY", n.ramp(M("ABSOLUTE", M("SUBTRACT", r, .40)), .13, .02), M("ADD", .72, M("MULTIPLY", M("ADD", a, b), .5)))
            h = M("MAXIMUM", h, q)
        m = mat.rgb(c)
        no = n.noise(2.2, 4, .6)
        col = n.mix(n.ramp(h, .18, .55), mat.rgb(under), n.mix(n.ramp(no, .35, .7), mat.shade(m, .62), mat.shade(m, 1.1)))
        return n.finish(col, rough, M("MULTIPLY", n.ramp(h, .2, .5), .9), n.bump(h, .9, .05))
    return named("mail", (c, under, size, wear, rough), make)


def plates(P, w=.42, h=.5, t=.045, mat_="lacquer #1c1512", lace="silk #8a1c1c", lift=.05, rows=None, round_=.35, off=.0, lap=.72):
    """small plates laced in overlapping rows on a grid of points (lines from the ridge down x steps, as cloth() gives it). w, h: size of a plate"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=1), axis=2)
    W = np.linalg.norm(np.diff(P, axis=0), axis=2).max(1).sum()
    H = np.median(L.sum(1))
    nr, nc = rows or max(2, int(H / (h * lap))), max(2, int(W / w))
    a, b = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = unit(np.cross(a, b))
    N = N * np.sign((N * (P - P.mean((0, 1)))).sum() or 1)
    r, c = P.shape[:2]

    def at(u, v, G):
        i, j = np.clip(u, 0, 1) * (r - 1), np.clip(v, 0, 1) * (c - 1)
        i0, j0 = np.minimum(i.astype(int), r - 2), np.minimum(j.astype(int), c - 2)
        e, f = (i - i0)[..., None], (j - j0)[..., None]
        return (G[i0, j0] * (1 - f) + G[i0, j0 + 1] * f) * (1 - e) + (G[i0 + 1, j0] * (1 - f) + G[i0 + 1, j0 + 1] * f) * e
    U, V = np.meshgrid((np.arange(nc) + .5) / nc, (np.arange(nr) + .35) / nr, indexing="ij")
    U = U + np.where(np.arange(nr) % 2, .25, -.25)[None] / nc * 0
    x = np.array([-.47, -.47, -.47 + round_ * .5, .47 - round_ * .5, .47, .47, 0])
    y = np.array([-.5, .5 - round_ * .5, .5, .5, .5 - round_ * .5, -.5, 0])
    q = np.stack([x, y], 1)
    out_v, out_f, k = [], [], 0
    u = (U[..., None] + q[None, None, :, 0] / nc).reshape(-1, 7)
    v = (V[..., None] + (q[None, None, :, 1] + .15) / nr / lap * .92).reshape(-1, 7)
    B, D = at(u, v, P), unit(at(u, v, N))
    hgt = off + lift * (.35 + q[:, 1])[None, :, None] + np.array([0, 0, 0, 0, 0, 0, .02])[None, :, None]
    top, bot = B + D * (hgt + t), B + D * hgt
    m = len(top)
    V_ = np.concatenate([np.concatenate([top, bot[:, :6]], 1).reshape(-1, 3)])
    F = []
    for i in range(6):
        j = (i + 1) % 6
        F += [(i, 6, j), (7 + i, i, j), (7 + i, j, 7 + j)]
    F = (np.arange(m)[:, None, None] * 13 + np.array(F)[None]).reshape(-1, 3)
    p = Part(V_, F, mat=mat_, smooth=False)
    c0 = p.centers()[0] - top[0].mean(0)
    n0 = np.cross(p.v[p.lv[1]] - p.v[p.lv[0]], p.v[p.lv[2]] - p.v[p.lv[0]])
    p = p if n0 @ D[0, 6] > 0 else p.flip()
    if lace:                                                    # cords over the plates
        for g in (-.2, .2):
            e = np.stack([at((U + g / nc).ravel(), (V + z / nr).ravel(), P) + unit(at((U + g / nc).ravel(), (V + z / nr).ravel(), N)) * (off + t + lift * (.42 + z) + .02) for z in (-.30, -.05, .2)], 1)
            i = np.repeat(np.arange(m), 1)
            z = locks(e, .055, .5, lace, up=np.repeat(unit(at(U.ravel(), V.ravel(), N))[:, None], 3, 1), shape=[(0, 1), (1, 1)])
            z.at.pop("tint", None)
            p = p + z
    return p


def cutout(fn, lo, hi, n=22):
    """flat Part in the xy plane: the region fn(x, y) < 0 cut cleanly out of a grid"""
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n), indexing="ij")
    D = fn(X, Y)
    V, F, idx = [], [], {}

    def pt(a, b=None):
        k = (a, b) if b is None or a < b else (b, a)
        if k not in idx:
            i, j = divmod(a, n)
            q = np.array([X[i, j], Y[i, j]])
            if b is not None:
                r, c = divmod(b, n)
                t = D[i, j] / (D[i, j] - D[r, c])
                q = q + (np.array([X[r, c], Y[r, c]]) - q) * t
            idx[k] = len(V)
            V.append((*q, 0))
        return idx[k]
    f = D.ravel()
    for i in range(n - 1):
        for j in range(n - 1):
            c = [i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1]
            o = []
            for a, b in zip(c, c[1:] + c[:1]):
                if f[a] < 0:
                    o.append(pt(a))
                if (f[a] < 0) != (f[b] < 0):
                    o.append(pt(a, b))
            if len(o) > 2:
                F.append(tuple(o))
    return Part(np.array(V), F) if F else None


def _seg(x, y, a, b, r, r2=None):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
    return np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1]) - (r + ((r if r2 is None else r2) - r) * t)


def _hand(x, y):
    d = np.hypot(x / 1.0, (y + .12) / 1.05) - .26
    for a, b, r in (((-.18, .05), (-.27, .52), .062), ((-.07, .1), (-.09, .66), .064), ((.06, .1), (.09, .64), .064), ((.17, .04), (.26, .50), .058), ((.18, -.16), (.46, .10), .070)):
        d = np.minimum(d, _seg(x, y, a, b, r))
    return d


def _poly(*p, r=.07):
    return lambda x, y: np.min([_seg(x, y, a, b, r) for a, b in zip(p, p[1:])], 0)


SIGNS = dict(hand=_hand, ring=lambda x, y: np.abs(np.hypot(x, y) - .40) - .085, disc=lambda x, y: np.hypot(x, y) - .45, bolt=_poly((-.12, .8), (.16, .35), (-.14, .1), (.16, -.3), (-.1, -.8), r=.06),
             stripes=lambda x, y: np.min([_seg(x, y, (-.42, k), (.42, k), .062) for k in (-.5, -.17, .17, .5)], 0), hail=lambda x, y: np.min([np.hypot(x - a, y - b) - .085 for a, b in ((-.4, .4), (0, .5), (.4, .35), (-.2, .1), (.25, 0), (-.42, -.25), (.02, -.3), (.42, -.4), (-.2, -.6))], 0),
             arrow=_poly((0, -.7), (0, .7), (-.28, .35), (0, .7), (.28, .35), r=.055), hoof=lambda x, y: np.maximum(np.abs(np.hypot(x, y * .9) - .30) - .08, -.26 - y), cross=lambda x, y: np.minimum(_seg(x, y, (-.4, 0), (.4, 0), .10), _seg(x, y, (0, -.4), (0, .4), .10)),
             moon=lambda x, y: np.maximum(np.hypot(x, y) - .45, .40 - np.hypot(x - .2, y)), bird=lambda x, y: np.min([_seg(x, y, (0, .3), (0, -.35), .09, .05), _seg(x, y, (0, .15), (.55, .05), .09, .05), _seg(x, y, (0, .15), (-.55, .05), .09, .05), _seg(x, y, (.55, .05), (.6, -.25), .05, .03), _seg(x, y, (-.55, .05), (-.6, -.25), .05, .03), _seg(x, y, (0, -.35), (.15, -.55), .05), _seg(x, y, (0, -.35), (-.15, -.55), .05)], 0))


def feather(l=1.9, w=.34, c="#e4ddcf", tip="#1c1714", bend=.12, bind="wool #9a2020"):
    """eagle feather hanging down from the origin, flat towards +X"""
    t = np.linspace(0, 1, 13)
    k = np.interp(t, [0, .10, .2, .7, .9, 1], [.10, .5, .85, 1, .72, .06]) * w / 2
    q = np.stack([[(.03 * math.cos(v * 1.5) + bend * a * a, v * b * (1 + .06 * math.sin(a * 40 + v)), -.12 - a * (l - .12)) for v in (-1, -.5, 0, .5, 1)] for a, b in zip(t, k)])
    i = int(9)
    p = rim_grid(q[:i + 1], .012, mat="feather " + c) + rim_grid(q[i:], .012, mat="feather " + tip)
    return p + tube([(.035 + bend * a * a, 0, -a * (l - .1)) for a in t], np.interp(t, [0, 1], [.028, .008]), 5, "bone #d9d0ba") + tube([(.02, 0, .03), (.02, 0, -.26)], .045, 7, bind) + locks(np.array([[(.02, y, -.2), (.05, y * 1.6, -.35), (.06, y * 2, -.52)] for y in (-.05, 0, .05)]), .08, .4, "wool #e8e0d0", up=(1.0, 0, 0))


def tassel(length=.9, r=.12, mat="wool #8a1c1c", cap="brass", seed=0, threads=26):
    """hangs down from the origin"""
    g = np.random.default_rng(seed)
    a = g.uniform(0, 2 * np.pi, threads)
    q = np.sqrt(g.uniform(.05, 1, threads)) * r
    t = np.linspace(0, 1, 5)
    P = np.stack([np.cos(a)[:, None] * q[:, None] * (.6 + .75 * t), np.sin(a)[:, None] * q[:, None] * (.6 + .75 * t), -.1 - (length - .1) * t * g.uniform(.9, 1, threads)[:, None]], -1)
    p = locks(P, r * .5, .5, mat, up=np.stack([np.cos(a), np.sin(a), 0 * a], 1)[:, None] + 0 * P, tip=.6)
    core = lathe([(r * .75, -length * .9), (r * .9, -length * .5), (r * .62, -.12)], 9, mat)
    for x in (p, core):
        x.at.pop("tint", None)
    return p + core + lathe([(r * .7, -.17), (r * .85, -.12), (r * .8, -.03), (r * .35, 0), (.0, .02)], 12, cap)


def bell_(r=.13, mat="brass"):
    """round jingle bell hanging down from the origin"""
    return ball(r, mat, 14).move(0, 0, -r * 1.25) + wire_ring(r * .3, r * .1, mat, seg=10) + tube(ring(16, r * 1.02)[:, [0, 1, 1]] * (1, 1, 0) + (0, 0, -r * 1.25), r * .1, 5, mat, closed=True)


class Dress:
    """what a mount can do with straps and cloth (mixed into Mount)"""

    def now(self, skip=(), blend=0.0):
        """distance from the body and all it carries at this moment, without those named in skip (words: arch, seat, holster, roll, pad, bag, cloth, strap); blend: rounds off the corners between them"""
        L = [self.s] + [f for n, f in self.load if n not in skip]
        for n, w in self.worn.items():
            if n not in skip:
                L.append(Field(w.D.copy(), w.lo, w.h, False))
        if len(L) == 1:
            return L[0]
        if not blend:
            return lambda P: np.min([f(P) for f in L], axis=0)

        def f(P):
            d = L[0](P)
            for g in L[1:]:
                d = smin(d, g(P), blend)
            return d
        return f

    def sd(self, P):
        return self.now()(P)

    def bulk(self, f, name="load"):
        """f: a Sculpt or function of points; what is laid on later goes over it"""
        self.load.append((name, f))
        return self

    def cover(self, P, t=.05, name="cloth"):
        """a thin thing on the grid of points P (as for sheet()); what is laid on later goes over it"""
        if name not in self.worn:
            self.worn[name] = Wear(self.s)
        self.worn[name].add(P, t)
        return self

    def at_skin(self, p, along=(1, 0, 0), off=0.0, on=None):
        """matrix that lays a small part on the skin next to p: its x along `along`, its z straight out"""
        s = on or self.s
        q = snap(s, [p], off)
        n = slope(s, q, .06)[0]
        x = np.asarray(along, float)
        x = unit(x - n * (x @ n))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(n, x), n, q[0]
        return m

    def lay(self, part, p, along=(1, 0, 0), off=0.0, label="tack", bone=None, both=False, on=None):
        """puts a small rigid part on the skin; it moves with the skin under it. both: also on the other side"""
        for sg in ((1, -1) if both else (1,)):
            q = part.xf(self.at_skin(p, along, off, on))
            q = q if sg > 0 else q.scale((1, -1, 1))
            c = np.asarray(p, float) * (1, sg, 1)
            w = {b: np.full(len(q.v), float(v[0])) for b, v in self.weights(c[None]).items()}
            q.w = w if not bone else {}
            self.put(q, label, bone)
        return self

    def way(self, pts, off=0.0, n=None, taut=12, closed=False, on=None):
        """line over the skin through pts, stretched like a strap; -> points, directions out of the skin"""
        s = on or self.sd
        P = path(pts, n or max(8, int(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1).sum() / .16)), closed)
        P = snap(s, P, off, 6)
        for _ in range(taut):
            Q = P.copy()
            if closed:
                Q = (np.roll(P, 1, 0) + 2 * P + np.roll(P, -1, 0)) / 4
            else:
                Q[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            e = off - s(Q)
            P = Q + slope(s, Q) * np.maximum(e, 0)[:, None]
        N = slope(s, P, .12)
        for _ in range(2):
            M = N.copy()
            M[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:])
            N = unit(M)
        return P, N

    def strap(self, pts, w=.22, t=.045, mat=None, off=.0, label="tack", both=False, bone=None, n=None, taut=12, closed=False, taper=None, on=None, sides=False, weights=None):
        """leather strap over the skin through pts. sides: the same on the other side"""
        P, N = self.way(pts, off, n, taut, closed, on)
        p = band(P, N, w, t, mat or self.leather, both, closed, taper)
        if weights:
            p.w = weights(p.v)
        e = unit(np.cross(np.gradient(P, axis=0), N)) * w * .4
        G = np.stack([P - e, P, P + e], 1)
        for sg in ((1, -1) if sides else (1,)):
            q = p if sg > 0 else p.scale((1, -1, 1))
            if sg < 0 and p.w:
                q.w = weights(q.v)
            self.put(q, label, bone)
            if label != "bridle":
                self.cover(G if sg > 0 else G[:, ::-1] * (1, -1, 1), t, "strap")
        return P

    def loop(self, o, normal, off=0.0, n=48, tight=True, on=None):
        """closed line where the plane through o cuts the body, tightened like a belt. o must lie inside the body"""
        s = on or self.sd
        a = unit(normal)
        u = unit(np.cross((0, 1, 0), a)) if abs(a[1]) < .9 else np.array([0, 0, 1.0])
        v = np.cross(a, u)
        t = np.linspace(0, 2 * np.pi, n * 3, endpoint=False)
        D = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        r = np.zeros(len(t))
        for _ in range(60):                                                                             # first way out
            r = r + np.maximum(off - s(np.asarray(o, float) + D * r[:, None]), 0) * .9
        q = np.stack([np.cos(t) * r, np.sin(t) * r], 1)
        if tight:
            q = hull(q)
        q = np.concatenate([q, q[:1]])
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        k = np.linspace(0, L[-1], n, endpoint=False)
        q = np.stack([np.interp(k, L, q[:, i]) for i in (0, 1)], 1)
        for _ in range(2):
            q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4
        P = np.asarray(o, float) + q[:, :1] * u + q[:, 1:] * v
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
        return P, unit(np.cross(T, a) * np.sign(((P - np.asarray(o, float)) * np.cross(T, a)).sum(1).mean()))

    def belt(self, o, normal, w=.3, t=.05, mat=None, off=0.0, label="tack", n=48, on=None, bone=None):
        """girth, noseband, neck strap: a closed band in a plane"""
        P, N = self.loop(o, normal, off, n, on=on)
        self.put(band(P, N, w, t, mat or self.leather, closed=True), label, bone)
        return P

    def collar(self, t=.5, w=.3, mat=None, th=.06, off=.05, tilt=0.0, tassels=None, bells=None, ornament=None, span=120, label="harness", metal="brass"):
        """band round the neck at the place t (0 shoulder, 1 head), tilt: degrees by which its lower part hangs back. Things hanging from it, spread over span degrees to both sides of the throat:
        tassels (colour, number, length), bells (number, radius, metal); ornament: a Part under the throat, hanging down from its origin"""
        c, d = self.neck_at(t)
        d = unit(rot("y", tilt) @ d)
        P, N = self.loop(c, d, off, 48)
        self.put(band(P, N, w, th, mat or self.leather, closed=True), label)
        g = unit(np.array([0, 0, -1.0]) - d * -d[2])
        a = np.degrees(np.arctan2((P - c) @ np.cross(d, g), (P - c) @ g))
        o = np.argsort(a)

        def drop(part, k):
            q = np.array([np.interp(k, a[o], P[o, i], period=360) for i in range(3)])
            n = np.array([np.interp(k, a[o], N[o, i], period=360) for i in range(3)])
            part = part.move(*(q + n * (th + .04) - (0, 0, w * .3)))
            part.w = {b: np.full(len(part.v), v[0]) for b, v in self.weights(q[None]).items()}
            self.put(part, label)
        if tassels:
            for i, k in enumerate(np.linspace(-span, span, tassels[1])):
                drop(tassel(tassels[2] * (1 - .25 * abs(k) / 180), .10, tassels[0], metal, i), k)
        if bells:
            for k in (np.linspace(-span * .8, span * .8, bells[0]) if bells[0] > 1 else [0.0]):
                drop(bell_(bells[1], bells[2]), k)
        if ornament is not None:
            drop(ornament, 0.0)
        return P

    def sling(self, part, at, both=True, label="load", bone=None, off=.03, soft=False, on=None):
        """hangs a load at the side, `at` = where its top edge touches. part: x along the animal, y outwards from 0, z up with its top at 0. soft: it gives way to the body"""
        s, p0 = on or self.now(), np.asarray(at, float)
        M = self.at_skin(p0, (1, 0, 0), off, s)
        n = unit(M[:3, 2] * (.35, 1, 0))
        x = np.cross(n, (0, 0, 1.0))
        B = np.eye(4)
        B[:3, 0], B[:3, 1], B[:3, 2], B[:3, 3] = x, n, (0, 0, 1), M[:3, 3]
        q = part.xf(B)
        for _ in range(4):
            e = off - s(q.v)
            if soft:
                q.v = q.v + slope(s, q.v, .1) * np.clip(e, 0, .4)[:, None] * .8
            q.v = q.v + n * max(0, np.percentile(e, 92 if soft else 99))
        lo, hi = q.v.min(0) + .08, q.v.max(0) - .08
        for sg in ((1, -1) if both else (1,)):
            g = q if sg > 0 else q.scale((1, -1, 1))
            w = {b: np.full(len(g.v), float(v[0])) for b, v in self.weights((p0 * (1, sg, 1))[None]).items()}
            g.w = {} if bone else w
            self.put(g, label, bone)
            m, h = (lo + hi) / 2 * (1, sg, 1), (hi - lo) / 2
            self.bulk(lambda Q, m=m, h=h: np.linalg.norm(np.maximum(np.abs(Q - m) - h, 0), axis=1) + np.minimum((np.abs(Q - m) - h).max(1), 0), "bag")
        return q

    def scabbard(self, at=(2.5, -1.9, 11.9), to=(-1.7, -2.15, 9.3), w=.42, mat=None, butt="walnut", metal="brass", label="load"):
        """rifle in a leather boot at the side; at: its mouth, to: its toe; butt: wood of the stock that looks out, None: empty. -> matrix of the mouth for an own gun (barrel along +X into the boot)"""
        s, m = self.now(), mat or self.leather
        P = self.way([at, (np.array(at) + to) / 2, to], w * .32, 16, 30, on=s)[0]
        k = np.linspace(0, 1, 16)
        o = ring(16, 1.0, k=2.6)
        T = P[-1] - P[0]
        up = np.cross(unit(T), (0, 1.0, 0))
        out = np.array([0, np.sign(at[1]), 0])
        self.put(sweep(P, o, m, up=up, scale=np.stack([np.interp(k, [0, 1], [.30, .16]) * w / .42, np.interp(k, [0, .25, 1], [.42, .34, .17]) * w / .42], 1)), label, self.BACK)
        for i in (0, 15):
            r = (.31, .43) if i == 0 else (.17, .18)
            F = frame(T, up)
            self.put(tube(np.stack([P[i] + F[:, 1] * a * r[0] * w / .42 + F[:, 2] * b * r[1] * w / .42 for a, b in ring(18, 1.0, k=2.6)]), .035, 6, m, closed=True), label, self.BACK)
        for i in (3, 10):                                       # hanging straps
            q = P[i] + out * .2
            self.strap([P[i] + (0, 0, .35), P[i] + (.1, 0, 1.0), P[i] * (1, .75, 1) + (.15, 0, 1.9)], .16, .035, m, .02, label, bone=self.BACK, n=10)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = frame(T, up), P[0]
        if butt:
            b = body([(-1.62, .10, -.62, -.06, 2.6), (-1.55, .13, -.62, -.02, 2.6), (-1.0, .12, -.42, .03, 2.4), (-.55, .10, -.22, .04, 2.2), (-.3, .11, -.17, .10, 2.4), (.4, .12, -.17, .13, 2.6)], 16, butt)
            b = b + box(.5, .20, .26, "blued", bevel=.03).move(.05, 0, .02) + plate([(-1.66, -.60), (-1.60, -.60), (-1.55, -.02), (-1.61, -.02)], .22, metal, bevel=.01) + tube(path([(-.30, 0, .10), (-.42, 0, .22), (-.36, 0, .30)], 6), .03, 6, "blued") + tube(path([(-.1, 0, -.16), (-.1, 0, -.33), (-.42, 0, -.34), (-.5, 0, -.2)], 9), .022, 6, metal)
            self.put(b.xf(M), label, self.BACK)
        self.bulk(lambda Q, a=P[0].copy(), b=P[-1].copy(): capsule(Q, a, b, .3, .2), "bag")
        return M

    def sign(self, kind, at, size=1.0, colour="#b03020", turn=0.0, both=False, off=.012):
        """painted mark on the coat. kind: SIGNS (hand ring disc bolt stripes hail arrow hoof cross moon bird) or fn(x, y) -> distance; size 1 = 13 cm half height; turn in degrees"""
        p = cutout(SIGNS[kind] if isinstance(kind, str) else kind, (-1, -1), (1, 1), 30).scale(size).rot("z", turn)
        m = "plain %s rough=.92 bumpy=.35 var=.3" % colour
        for sg in ((1, -1) if both else (1,)):
            a = np.asarray(at, float) * (1, sg, 1)
            M = self.at_skin(a, (1, 0, 0), 0, self.s)
            y = unit(np.array([0, 0, 1.0]) - M[:3, 2] * M[2, 2])
            M[:3, 0], M[:3, 1] = np.cross(y, M[:3, 2]), y
            q = p.xf(M).mat(m)
            q.v = snap(self.s, q.v, off, 6)
            n = q.normals()
            if (n * slope(self.s, q.v)).sum() < 0:
                q = q.flip()
            self.put(q, "paint")
        return self

    # ---- cloth
    def fall(self, T, D, length, off=.05, on=None, step=.11, flare=.04):
        """lines of cloth that start on top at T, go outwards along D over the body and hang straight down from its widest place. -> points (lines, steps, 3), way on which each line leaves the body"""
        s = on or self.sd
        T, D = np.asarray(T, float), unit(D)
        m = int(np.ceil(length / step)) + 1
        p = snap(s, T, off)
        out, free = [p], np.full(len(T), np.nan)
        side = D * (1, 1, 0)
        for i in range(1, m):
            n = slope(s, p, .08)
            d = D - n * (D * n).sum(1)[:, None]
            nn = n - unit(np.cross(D, (0, 0, 1))) * (n * unit(np.cross(D, (0, 0, 1)))).sum(1)[:, None]          # the skin's direction within the plane of the line
            nn = unit(nn)
            h, z = (nn * side).sum(1), nn[:, 2]
            d = side * z[:, None] - np.array([0, 0, 1.0]) * h[:, None]                                         # along the skin, outwards and down
            hang = np.isfinite(free) | ((z < .02) & (i * step > .5))
            free = np.where(np.isnan(free) & hang, (i - 1) * step, free)
            d = np.where(hang[:, None], side * flare - (0, 0, 1.0), d)
            q = p + unit(d) * step
            e = off - s(q)
            g = np.where(hang[:, None], side, nn)
            q = q + g * np.where(hang, np.maximum(e, 0), np.clip(e, -.05, .3))[:, None]
            p = p + unit(q - p) * step
            e = off - s(p)
            p = p + side * np.maximum(e, 0)[:, None] * hang[:, None]
            out.append(p)
        free = np.where(np.isnan(free), length, free)
        return np.stack(out, 1), free

    def cloth(self, line, drop, mat, t=.05, hem_z=None, off=.04, nu=40, nv=26, folds=.10, wave=1.3, both=True, label="cloth", hem=.35, seed=1, on=None, flare=.04, start=0.0, bone=None, smooth=2, lean=None, fur=None, corner=0.0, skip=("arch", "roll"), layer=True):
        """a cloth over the back; what is laid on later goes over it (layer=False: not).
        line: rows (x, z ignored) or (x, y, z, turn) of the ridge from back to front: x along the back, turn = degrees by which the side lines are turned towards the tail (+) or the head (-), to go round the rump or the breast;
        drop: rows (place 0-1 along the line, length of the cloth down the side): the outline of the lower edge; or hem_z: rows (place, height of the edge over the ground); start: where the side begins (0 = the ridge) as a number or rows like drop;
        corner: radius of the lower corners (or (rear, front)); lean: rows (place, shift of the lower edge along the back) for slanting ends; fur: dict(n=, l=, w=, mat=) tufts of hair on it;
        folds: depth of the folds of the hanging part, wave: their distance; both: one piece over both sides, otherwise only the left side"""
        on = on or self.now(skip, .35)
        L = np.array([r if len(r) == 4 else (r[0], 0, 99, r[1] if len(r) > 1 else 0) for r in line], float)
        k = np.linspace(0, 1, nu)
        if corner:
            k = .55 * k + .45 * (1 - np.cos(np.pi * k)) / 2
        a = np.concatenate([[0], np.cumsum(np.hypot(np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1), np.abs(np.diff(L[:, 3])) / 28))])
        L = np.stack([np.interp(k * a[-1], a, L[:, i]) for i in range(4)], 1)
        top = ray(on, np.stack([L[:, 0], L[:, 1], np.full(nu, 9.9)], 1), (0, 0, 1), 8.0)
        T = np.where(L[:, 2:3] < 90, L[:, :3], top)
        r = np.radians(L[:, 3])
        D = np.stack([-np.sin(r), np.cos(r), 0 * r], 1)
        g = lambda q: np.full(nu, float(q)) if np.isscalar(q) else np.interp(k, *spline_table(q, 80)[:, :2].T)
        S0, S1 = g(start), g(drop) if hem_z is None else np.full(nu, 13.0)
        F, free = self.fall(T, D, S1.max() + .2, off, on, flare=flare)
        if hem_z is not None:
            S1 = np.array([np.interp(-z, -np.minimum.accumulate(F[i, :, 2]), np.arange(F.shape[1]) * .11) for i, z in enumerate(g(hem_z))])
            for _ in range(3):
                S1[1:-1] = (S1[:-2] + 2 * S1[1:-1] + S1[2:]) / 4
        if corner:                                              # quarter circles at the lower corners
            c0, c1 = corner if isinstance(corner, (tuple, list)) else (corner, corner)
            for r_, d in ((c0, k * a[-1]), (c1, (1 - k) * a[-1])):
                if r_:
                    S1 = S1 - r_ * (1 - np.sqrt(np.clip(1 - np.clip(1 - d / r_, 0, 1) ** 2, 0, 1)))
        v = np.linspace(0, 1, nv)
        s = S0[:, None] + (S1 - S0)[:, None] * v
        m = F.shape[1]
        st = np.arange(m) * .11
        P = np.stack([np.stack([np.interp(s[i], st, F[i, :, j]) for j in range(3)], 1) for i in range(nu)])
        if lean is not None:
            P[..., 0] += g(lean)[:, None] * (v ** 1.3)[None]
        for i in range(smooth * 3):                             # tension: evens out neighbouring lines, then lifts what sank in
            Q = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4 - P[1:-1]
            t_ = unit(np.gradient(P, axis=1))[1:-1]
            P[1:-1] += Q - t_ * (Q * t_).sum(2, keepdims=True) * (.9 if i % 3 else .5)
            P[:, 1:-1] = P[:, 1:-1] * .5 + (P[:, :-2] + P[:, 2:]) * .25
            if i % 3 == 2:
                q = P.reshape(-1, 3)
                P = (q + slope(on, q, .1) * np.clip(off - on(q), 0, .5)[:, None]).reshape(P.shape)
        rg = np.random.default_rng(seed)
        U = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, -1], axis=0), axis=1))])
        hang = sstep(s - free[:, None], -.3, 2.6)
        if folds:
            ph = rg.uniform(0, 6, 3)
            f = .55 * np.sin(U * 2 * np.pi / wave + ph[0] + .8 * np.sin(U * 1.1 + ph[1])) + .45 * np.sin(U * 2 * np.pi / (wave * 1.7) + ph[2])
            P = P + D[:, None] * (folds * hang * (1 + f[:, None]))[..., None]
            tn = unit(np.gradient(P[:, -1], axis=0))
            P = P + tn[:, None] * (folds * .5 * hang * np.cos(U * 2 * np.pi / wave + ph[0])[:, None])[..., None]
        q = P.reshape(-1, 3)
        P = (q + slope(on, q, .08) * np.clip(off - on(q), 0, .5)[:, None]).reshape(P.shape)
        one = both and np.isscalar(start) and start == 0
        if one:
            P = np.concatenate([(P * (1, -1, 1))[:, :0:-1], P], 1)
            s = np.concatenate([-s[:, :0:-1], s], 1)
        p = sheet(P[:, ::-1], t, mat, hem, np.stack([np.repeat(L[:, :1] - L[:, 3:] / 28, P.shape[1], 1), s], -1)[:, ::-1])
        for sg in ((1, -1) if both and not one else (1,)):
            self.put(p if sg > 0 else p.scale((1, -1, 1)), label, bone)
            if fur:
                q = pelt(P if sg > 0 else P * (1, -1, 1), seed=seed, **{"mat": mat, **fur})
                self.put(q, label, bone)
            if layer:
                self.cover(P[:, ::-1] if sg > 0 else P * (1, -1, 1), t * .5 + .01)
        return P

    def roll(self, at, length=4.4, r=.5, mat="wool #5a5f66", ends="spiral", end_mat=None, straps=3, strap_mat=None, sag=.25, square=2.0, metal="brass", label="load", bone=None, lace=None, turn=0.0):
        """a roll across the back (cloak, blanket, valise). at: its middle, or only its place x along the back; then it lies on what is there. ends: spiral (rolled cloth), flat (a sewn case); square: 2 round, 4 boxy; lace: colour of a band round the flat ends"""
        if np.isscalar(at):
            at = (at, 0, self.back(at, [0, .4, -.4]).max() + r * .92)
        n = 25
        t = np.linspace(-1, 1, n)
        k = np.where(np.abs(t) > .9, np.sqrt(np.clip(1 - ((np.abs(t) - .9) / .1) ** 2 * (.35 if ends == "flat" else .25), 0, 1)), 1)
        P = np.stack([0 * t, t * length / 2, -sag * t ** 2 * np.abs(t)], 1)
        P = snap_out(self.sd, P + at, r) - at
        q = 1 + .018 * np.sin(t * 19 + 1) + (0 if ends == "flat" else .02 * np.sin(t * 31))
        for x in (np.linspace(-.72, .72, straps) if straps else ()):                                      # the straps bite in
            q = q - .07 * np.exp(-((t - x) / .05) ** 2)
        p = sweep(P, ring(24, 1, k=square), mat, up=(0, 0, 1), scale=r * k * q)
        for sg in (1, -1):
            e, m = P[-1 if sg > 0 else 0], end_mat or mat
            if ends == "spiral":
                a = np.linspace(0, 5.2 * 2 * np.pi, 90)
                p = p + tube(np.stack([np.cos(a) * a * r * .84 / a[-1], 0 * a, np.sin(a) * a * r * .84 / a[-1]], 1) + e, r * .085, 5, m, caps=False)
            else:
                o = ring(28, r * .82, k=square)
                p = p + plate(o, .07, m, plane="xz", bevel=.02).move(*(e + (0, sg * .015, 0)))
                if lace:
                    p = p + tube(np.stack([o[:, 0] * .93, 0 * o[:, 0], o[:, 1] * .93], 1) + e + (0, sg * .055, 0), .045, 6, lace, closed=True)
        sm = strap_mat or self.leather
        for x in (np.linspace(-.72, .72, straps) if straps else ()):
            i = int(round((x + 1) / 2 * (n - 1)))
            o = ring(24, 1, k=square)[::-1] * r * .985
            p = p + band(np.stack([o[:, 0], 0 * o[:, 0], o[:, 1]], 1) + P[i], np.stack([o[:, 0], 0 * o[:, 0], o[:, 1]], 1), .19, .045, sm, closed=True)
            p = p + buckle(.19, None, .02, metal, sm).rot("y", 50).move(*(P[i] + (r * .80, 0, r * .72)))
        self.put(p.rot("z", turn).move(*at), label, bone or self.BACK)
        c = np.asarray(at, float) + P[::4]
        self.bulk(lambda Q: np.min([np.linalg.norm(Q - v, axis=1) for v in c], 0) - r, "roll")
        return self

    def bag(self, at, w=1.5, h=1.4, d=.5, mat=None, flap=.62, metal="brass", straps=1, both=True, label="load", bone=None, badge=None, on=None):
        """flat bag hanging at the side (saddle bags, wallets, holsters for shoes): its middle on the skin next to `at`. w along the horse, h height, d thickness"""
        m = mat or self.leather
        o = np.array([(-.5, -.5), (.5, -.5), (.5, .32), (.42, .46), (.28, .5), (-.28, .5), (-.42, .46), (-.5, .32)]) * (w, h)
        a = np.linspace(0, 1, 9)
        k = np.sqrt(np.clip(1 - ((a - .5) / .53) ** 2 * .55, 0, 1))
        c = ring(30, .5, k=5) * (w, h)
        rows = np.stack([np.c_[c * (.9 + .1 * q), np.full(30, d * z)] for z, q in zip(a, k * 2 - 1)])
        rows[:, :, 1] += (np.sin(np.linspace(0, np.pi, 9)) * d * .10)[:, None]
        p = grid(rows, wrap=True, caps=True, mat=m)
        u, v = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(0, 1, 9))                                    # flap folded over the top edge
        y = -h * .5 + np.interp(v, [0, .15, 1], [.10, -.02, h * flap])
        z = d * np.interp(v, [0, .15, .3, 1], [.1, .75, 1.10, 1.10]) + .02
        x = u * w * .5 * np.interp(v, [0, .5, .8, 1], [.97, 1.0, .96, .74])
        g = np.stack([x, y - (1 - np.abs(u) ** 3) * 0 + (v == 1) * (1 - np.abs(u) ** 2.2) * h * .10, z - .05 * np.abs(u) ** 4], -1)
        p = p + sheet(g[:, ::-1] if True else g, .045, m, 0)
        for x in (np.linspace(-.25, .25, straps) * w if straps > 1 else [0.0]):
            q = np.array([(x, -h * .3, d * 1.14 + .03), (x, h * .05, d * 1.14 + .03), (x, h * (flap - .4), d * 1.13 + .03), (x, h * (flap - .28), d * 1.05 + .02)])
            p = p + band(path(q, 9), np.tile([0, 0, 1.0], (9, 1)), .16, .035, m) + buckle(.16, None, .018, metal, m).rot("z", 90).move(x, h * (flap - .42), d * 1.14 + .06)
        if badge is not None:
            p = p + badge.move(0, -h * .05, d * 1.14 + .05)
        for sg in ((1, -1) if both else (1,)):
            c = np.asarray(at, float)
            M = self.at_skin(c, (1, 0, 0), .02, on or self.sd)
            M[:3, 2] = unit(M[:3, 2] * (1, 1, .25))                                                     # hangs upright
            M[:3, 0] = unit(np.cross((0, 0, -1.0), M[:3, 2]))
            M[:3, 1] = np.cross(M[:3, 2], M[:3, 0])
            q = p.xf(M)
            q = q if sg > 0 else q.scale((1, -1, 1))
            w_ = {b: np.full(len(q.v), float(v[0])) for b, v in self.weights(c[None] * (1, sg, 1)).items()}
            if not bone:
                q.w = w_
            self.put(q, label, bone)
        return self


def snap_out(s, P, off):
    """moves only the points that lie too deep"""
    P = np.asarray(P, float).copy()
    for _ in range(4):
        P = P + (0, 0, 1.0) * np.maximum(off - s(P), 0)[:, None]
    return P


def pelt(P, n=300, l=.4, w=.16, mat="wool #d8d0bc", curl=.3, seed=1, along=None, tint=.25, lift=.35):
    """tufts of fleece or fur on a grid of points (as cloth() returns it). l: length, w: width, curl: how much they wander"""
    r = np.random.default_rng(seed)
    a, b = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = unit(np.cross(a, b))
    N = N * np.sign(np.median(N[..., 2]) or 1)
    A = np.linalg.norm(np.cross(a, b), axis=2).ravel()
    i = r.choice(len(A), n, p=A / A.sum())
    u, v = np.unravel_index(i, P.shape[:2])
    jit = r.uniform(-.5, .5, (n, 2))
    q = P[u, v] + a[u, v] * jit[:, :1] + b[u, v] * jit[:, 1:]
    m = N[u, v]
    d = np.tile([0, 0, -1.0], (n, 1)) + np.c_[r.normal(size=(n, 2)) * curl, np.zeros(n)] if along is None else np.tile(unit(along), (n, 1)) + r.normal(size=(n, 3)) * curl
    d = unit(d - m * (d * m).sum(1)[:, None] + np.c_[0 * u, np.sign(q[:, 1]) * .02, 0 * u])
    t = np.linspace(0, 1, 4 if l > .5 else 3)
    L = l * r.uniform(.7, 1.25, n)
    Q = q[:, None] + d[:, None] * (t[None] * L[:, None])[..., None] + m[:, None] * (.02 + lift * l * np.sin(t * 2.4)[None] * r.uniform(.6, 1.2, n)[:, None])[..., None]
    Q = Q + np.cross(d, m)[:, None] * (np.sin(t * 3 + r.uniform(0, 6, n)[:, None]) * curl * l * .25 * t)[..., None]
    p = locks(Q, w * r.uniform(.7, 1.3, n), .4, mat, up=np.repeat(m[:, None], len(t), 1), tint=r.uniform(-tint, tint, n), tip=.25)
    return p


def hull(q):
    """outline of the convex hull of 2D points, counter-clockwise"""
    o = np.lexsort((q[:, 1], q[:, 0]))
    p = q[o]

    def half(p):
        h = []
        for a in p:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (a[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (a[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(a)
        return h[:-1]
    return np.array(half(p) + half(p[::-1]))


def sheet(P, t=.05, mat="wool #23305a", hem=.35, cl=None):
    """cloth of thickness t over a grid of points (outside = towards rows x columns), with the fields the fabric materials need"""
    P = np.asarray(P, float)
    r, c = P.shape[:2]
    a, b = np.gradient(P, axis=0), np.gradient(P, axis=1)
    p = rim_grid(P, t, hem, mat)
    # which grid point does every point of the part come from
    top = np.arange(r * c)
    i = np.r_[np.zeros(c - 1, int), np.arange(r - 1), np.full(c - 1, r - 1), np.arange(r - 1, 0, -1)]
    j = np.r_[np.arange(c - 1), np.full(r - 1, c - 1), np.arange(c - 1, 0, -1), np.zeros(r - 1, int)]
    edge = i * c + j
    E = P[i, j]
    E2 = np.concatenate([E, E[:1]])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(E2, axis=0), axis=1))])
    cor = L[[0, c - 1, c + r - 2, 2 * c + r - 3]]
    tot = L[-1]
    dense = 6
    Q = (E2[:-1, None] + (E2[1:] - E2[:-1])[:, None] * (np.arange(dense) / dense)[None, :, None]).reshape(-1, 3)
    W = (L[:-1, None] + np.diff(L)[:, None] * (np.arange(dense) / dense)).ravel()
    ed = np.abs(W[:, None] - cor[None])
    way = np.minimum(ed, tot - ed).min(1)
    X = P.reshape(-1, 3)
    d, near = np.full(len(X), 9.0), np.zeros(len(X), int)
    for k in range(0, len(X), 400):
        D = np.linalg.norm(X[k:k + 400, None] - Q[None], axis=2)
        near[k:k + 400] = D.argmin(1)
        d[k:k + 400] = D.min(1)
    w = PITCH.get(mat)
    if w:                                                       # whole teeth from corner to corner
        S = np.diff(np.r_[cor, tot])
        k = np.clip(np.searchsorted(cor, W, "right") - 1, 0, 3)
        way = way * (np.maximum(np.round(S / w), 1) * w / S)[k]
    rings = (len(p.v) - r * c * (1 if hem else 2)) // len(edge)
    src = np.concatenate([top, np.tile(edge, rings)] + ([] if hem else [top]))
    p.at["hem"], p.at["run"] = d[src], way[near][src]
    if cl is not None:
        p.at["cl"] = np.c_[np.asarray(cl, float).reshape(-1, 2), np.zeros(r * c)][src]
    return p


# ================================================================ the mount: an animal that can be dressed
class Mount(Figure, Dress):
    """an animal on its rig. s: its Sculpt in the own frame, skin: its Part with weights in the own frame.
    put() adds a part given in the own frame; without weights or bone it takes those of the nearest skin"""

    def __init__(self, name, rig_name, turn, s, skin, size=1.0):
        W = rig(rig_name)["skeletons"][0]
        place = {n: W["world"][i][:3, 3] * size for i, n in enumerate(W["names"])} if size != 1 else None
        super().__init__(name, rig_name, place)
        self.turn_m, self.s, self.skin_part, self.size, self.own = turn, s, skin, size, {}
        self.load, self.worn, self.leather = [], {}, hide()
        from mathutils.kdtree import KDTree
        self.kd = KDTree(len(skin.v))
        for i, v in enumerate(skin.v):
            self.kd.insert(v, i)
        self.kd.balance()
        self.wn = list(skin.w)
        self.wm = np.stack([skin.w[n] for n in self.wn], 1)

    def weights(self, P, k=4):
        """bone weights of the nearest skin"""
        out = np.zeros((len(P), len(self.wn)))
        for i, p in enumerate(P):
            f = self.kd.find_n(p, k)
            d = np.array([1 / (q[2] + .02) for q in f])
            out[i] = (self.wm[[q[1] for q in f]] * d[:, None]).sum(0) / d.sum()
        return {n: out[:, j] for j, n in enumerate(self.wn) if out[:, j].max() > .004}

    def put(self, part, label="tack", bone=None):
        if bone:
            part = part.skin(bone)
        elif not part.w:
            part = part.copy()
            part.w = self.weights(part.v)
        part = part.copy()
        part.mats = [self.own.get(x, x) for x in part.mats]
        part.at.setdefault("rest", part.v.copy())
        if label not in ("coat", "eyes", "hair", "hooves"):
            part.at.setdefault("hem", np.full(len(part.v), 9.0))
            part.at.setdefault("run", np.zeros(len(part.v)))
            part.at.setdefault("cl", part.v * (1, 1, 0))
        m = np.eye(4)
        m[:3, :3], m[2, 3] = self.turn_m * self.size, -self.low * self.size
        self.add(part.xf(m), label)
        return self

    LOOSE = {}                                                  # bone -> (its child, largest twist round itself in degrees)
    BACK = "skin_spine3"                                        # bone that carries the saddle
    low = 0.0                                                   # height of the ground in the own frame (a couched camel keeps the places of a standing one)

    def paint(self, name, fn, key=""):
        """an own material of this animal: parts made of `name` get it, other animals keep theirs"""
        n = "%s.%s" % (name, hashlib.md5(("%s %s" % (key, fn if isinstance(fn, str) else "")).encode()).hexdigest()[:8])
        self.own[name] = n
        if n not in mat.DEFINED:
            mat.define(n, fn if isinstance(fn, str) else fresh(fn))
        return n

    def play(self, anim, start=0, name=None):
        """the game's idle poses twist some cannon bones by a quarter turn round themselves; this moves the twist out of them"""
        act, n = super().play(anim, start, name)
        from mathutils import Quaternion, Matrix
        import civrig
        bag = act.layers[0].strips[0].channelbag(self.arm.animation_data.action_slot)
        loc = np.array(self.arm["civ_local"]).reshape(-1, 4, 4)
        fr = np.arange(n + 1) + start

        def keys(b, val=None):
            pa = 'pose.bones["%s"].rotation_quaternion' % b
            fc = [bag.fcurves.find(pa, index=k) for k in range(4)]
            if val is None:
                return [Quaternion([c.evaluate(f) if c else d for c, d in zip(fc, (1, 0, 0, 0))]).normalized() for f in fr]
            for k in range(4):
                if fc[k]:
                    bag.fcurves.remove(fc[k])
                c = bag.fcurves.new(pa, index=k, group_name=b)
                c.keyframe_points.add(len(fr))
                c.keyframe_points.foreach_set("co", np.stack([fr, [q[k] for q in val]], 1).ravel())
                c.keyframe_points.foreach_set("interpolation", [1] * len(fr))
                c.update()
        for b, (kid, most) in self.LOOSE.items():
            q = keys(b)
            tw = np.degrees([2 * math.atan2(v.y, v.w) for v in q])                                      # round the bone's own length
            tw = (tw + 180) % 360 - 180
            cut = tw - np.clip(tw, -most, most)
            if np.abs(cut).max() < 3:
                continue
            T = [Quaternion((0, 1, 0), math.radians(a)) for a in cut]
            keys(b, [v @ t.inverted() for v, t in zip(q, T)])
            if kid:
                L = (civrig.CI @ Matrix(loc[self.names.index(kid)].tolist()) @ civrig.C).to_3x3().normalized()
                t3 = [(L.inverted() @ t.to_matrix() @ L).to_quaternion() for t in T]
                new, last = [], None
                for t, v in zip(t3, keys(kid)):
                    v = t @ v
                    v = -v if last is not None and v.dot(last) < 0 else v
                    new.append(v)
                    last = v
                keys(kid, new)
        return act, n


def cached(key, make):
    """result of make(), kept on disk under the text key"""
    f = os.path.join(OUT, "cache", hashlib.md5(key.encode()).hexdigest() + ".pkl")
    if os.path.exists(f):
        try:
            return pickle.load(open(f, "rb"))
        except Exception:
            pass
    x = make()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    t = f + ".tmp%d" % os.getpid()
    pickle.dump(x, open(t, "wb"))
    try:
        os.replace(t, f)
    except OSError:
        pass
    return x




SRC = hashlib.md5("".join(inspect.getsource(x) for x in (Flesh, nets, lens_end, lens_ball, lens_low, lens_leg, trunk, legs, skull, muscles, flesh, limb_weights, smooth_weights)).encode() + repr((LENSES and 1, EYE, HEAD_O)).encode()).hexdigest()


def body_part(o, h):
    """distance field and skin of a horse of the given form, kept on disk"""

    def make():
        s = flesh(o)
        p = s.skin(h, LENSES)
        z = p.v[:, 2]
        w = smooth_weights(p, limb_weights(p.v), 24, keep=np.where(z < 5.5, .6, np.where((p.v[:, 0] < -6.5) & (z > 11.2), .7, 0)))
        q = Field.of(s)
        return dict(v=p.v, lv=p.lv, fs=p.fs, w={k: x.astype(np.float32) for k, x in w.items() if x.max() > .003}, field=(q.D, q.lo, q.h))
    d = cached("horse2 %s %s %s" % (SRC, sorted(o.items()), h), make)
    p = Part(d["v"], lv=d["lv"], fs=d["fs"], mat="coat")
    p.w = {k: x.astype(float) for k, x in d["w"].items()}
    return Field(*d["field"]), p


def capsule(P, a, b, ra, rb):
    """distance to a cone with round ends"""
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * d, axis=1) - (ra + (rb - ra) * t)


def snap_side(s, P, off, sg):
    """pushes points outwards to the side until they lie on the body"""
    P = np.asarray(P, float).copy()
    for _ in range(5):
        P[:, 1] += sg * np.maximum(off - s(P), 0)
    return P


def fringe(P, length=.8, mat="leather #b08a58", side=1, s=None, w=.05, seed=2):
    """thin thongs hanging from the points P"""
    r = np.random.default_rng(seed)
    n = len(P)
    t = np.linspace(0, 1, 5)
    Q = np.asarray(P, float)[:, None] + np.stack([r.normal(size=n)[:, None] * .08 * t, 0 * t + r.uniform(0, .05, n)[:, None] * side * t, -length * t * r.uniform(.8, 1.1, n)[:, None]], -1)
    if s is not None:
        Q = snap_side(s, Q.reshape(-1, 3), .03, side).reshape(Q.shape)
    p = locks(Q, w, .35, mat, up=(0, float(side), .1), shape=[(0, 1), (1, .8)])
    p.at.pop("tint", None)
    return p


# seat rows: x, height of the top, half width, bulge. The back is about 12.45 high at x -3, 12.05 at 0, 12.25 at 1.3, 12.6 at 2.8; the game's rider sits at x -.2, height 13.15
_deep = [(-1.75, 13.55, .55), (-1.45, 13.62, .95), (-1.05, 13.38, 1.05), (-.5, 13.12, 1.0), (.2, 13.05, .85), (.8, 13.12, .68), (1.3, 13.32, .55), (1.62, 13.25, .4)]
_flat = [(-1.7, 13.2, .6), (-1.35, 13.32, .95), (-.7, 13.15, 1.0), (.1, 13.08, .85), (.9, 13.12, .62), (1.5, 13.28, .48), (1.8, 13.1, .3)]
_slung = [(-1.35, 13.35, .8), (-.7, 13.14, .92), (0, 13.05, .86), (.7, 13.12, .74), (1.35, 13.35, .6)]
_flap = dict(line=[(-1.0, 0), (1.95, 0)], start=.95, drop=[(0, 3.9), (.5, 4.2), (1, 3.9)], corner=1.15, mat="$leather")
SADDLES = dict(
    hussar=dict(seat=dict(rows=_slung, mat="$leather"), arches=[dict(x=1.5, h=1.32, w=1.15, lean=12, mat="oak wear=.5", trim="$leather"), dict(x=-1.5, h=1.85, w=1.15, shape="spoon", lean=-16, mat="oak wear=.5", trim="$leather")],
                flaps=[dict(line=[(-1.7, 0), (1.7, 0)], start=.8, drop=[(0, 2.2), (1, 2.2)], corner=.4, mat="$leather")], girth=dict(x=1.45, w=.42), stirrup="iron", under=[dict(line=[(-2.6, 0), (2.7, 0)], drop=None, hem_z=[(0, 10.5), (1, 10.5)], mat="$cloth", t=.12)], colour="#8a8578"),
    dragoon=dict(seat=dict(rows=_deep, mat="$leather"), arches=[dict(x=-1.62, h=1.35, w=1.05, shape="flat", lean=-18, mat="$leather", trim="$metal", t=.2), dict(x=1.62, h=1.15, w=.95, shape="round", lean=14, mat="$leather", trim="$metal", t=.2)], flaps=[_flap], girth=dict(x=1.3, w=.42), stirrup="iron"),
    english=dict(seat=dict(rows=_flat, mat="$leather"), flaps=[_flap], girth=dict(x=1.2, w=.42), stirrup="iron"),
    mcclellan=dict(seat=dict(rows=[(-1.65, 13.35, .5), (-1.4, 13.55, .95), (-1.0, 13.36, 1.0), (-.4, 13.13, .95), (.3, 13.08, .82), (.9, 13.22, .7), (1.35, 13.5, .62), (1.62, 13.35, .4)], mat="$leather", cuts=lambda s: s.cut("cap", (-.75, 0, 13.5), (.8, 0, 13.5), .62, .5, k=.05)),
                   flaps=[dict(line=[(-1.75, 0), (1.75, 0)], start=.8, drop=[(0, 2.2), (1, 2.2)], corner=.6, mat="$leather")], extra="mcclellan", girth=dict(x=.55, top=9.6, w=.55, mat="wool #2f3a5a", buckles=None), stirrup="hooded", leather=None),
    stock=dict(seat=dict(rows=[(-1.95, 13.3, .6), (-1.7, 13.78, 1.05), (-1.3, 13.55, 1.12), (-.6, 13.15, 1.02), (.2, 13.05, .85), (.8, 13.15, .75), (1.25, 13.45, .85), (1.55, 13.42, .8), (1.85, 13.1, .45)], mat="$leather"),
               flaps=[dict(line=[(-3.0, 0), (2.1, 0)], start=.75, drop=[(0, 3.0), (.5, 3.1), (1, 2.9)], corner=.55, mat="$leather"), dict(line=[(-.15, 0), (1.45, 0)], start=1.0, drop=[(0, 4.8), (1, 4.8)], corner=.6, mat="$leather", off=.05)],
               extra="stock", girth=[dict(x=1.55, w=.5, mat="wool #8a7a5a", buckles=None), dict(x=-1.0, w=.25)], stirrup="wood", metal="silver"),
    charro=dict(seat=dict(rows=[(-1.9, 13.4, .6), (-1.65, 13.95, 1.0), (-1.25, 13.6, 1.08), (-.6, 13.15, 1.0), (.2, 13.05, .85), (.8, 13.15, .7), (1.25, 13.4, .7), (1.6, 13.3, .55)], mat="$leather"),
                flaps=[dict(line=[(-3.2, 0), (2.2, 0)], start=.75, drop=[(0, 3.5), (.5, 3.6), (1, 3.3)], corner=.6, mat="$leather"), dict(line=[(-.15, 0), (1.45, 0)], start=1.0, drop=[(0, 4.9), (1, 4.9)], corner=.6, mat="$leather", off=.05)], extra="charro", girth=dict(x=1.3, w=.6, mat="rope", buckles=None), stirrup="wood", metal="silver"),
    gaucho=dict(seat=dict(rows=[(-1.75, 13.0, .7), (-1.4, 13.2, 1.15), (-.4, 13.1, 1.12), (.6, 13.1, 1.05), (1.4, 13.2, .95), (1.75, 13.0, .5)], mat="$leather", k=3.2, cuts=lambda s: s.cut("cap", (-2.2, 0, 13.45), (2.2, 0, 13.45), .42, .42, k=.3)), over=[], extra="gaucho", girth=None, stirrup="ring", metal="silver"),
    turkish=dict(seat=dict(rows=_deep, mat="$velvet"), arches=[dict(x=1.6, h=1.75, w=.95, shape="peak", lean=12, mat="$velvet", trim="$metal", t=.24, knob=(.17, "$metal")), dict(x=-1.6, h=2.0, w=1.0, shape="flat", lean=-20, mat="$velvet", trim="$metal", t=.22)],
                 flaps=[dict(line=[(-1.2, 0), (1.8, 0)], start=.9, drop=[(0, 3.9), (.5, 4.2), (1, 3.9)], corner=1.3, mat="$trimmed")], girth=dict(x=1.35, w=.42), stirrup="shovel", stirrup_mat="gold", metal="gold", weave="velvet"),
    moroccan=dict(seat=dict(rows=_deep, mat="$velvet"), arches=[dict(x=1.6, h=2.0, w=1.0, shape="spoon", lean=6, mat="$velvet", trim="$metal", t=.24), dict(x=-1.65, h=2.7, w=1.15, shape="flat", lean=-14, mat="$velvet", trim="$metal", t=.24)],
                  flaps=[dict(line=[(-1.5, 0), (1.9, 0)], start=.9, drop=[(0, 3.3), (1, 3.3)], corner=.5, mat="$trimmed")], girth=dict(x=1.35, w=.42), stirrup="shovel", stirrup_mat="iron", weave="velvet"),
    persian=dict(seat=dict(rows=_flat, mat="$velvet"), arches=[dict(x=1.7, h=1.7, w=.9, shape=[(0, 1), (.08, .96), (.12, .7), (.2, .42), (.5, .24), (1, 0)], lean=18, mat="$paint", trim=None, t=.22, knob=(.24, "$metal")), dict(x=-1.6, h=1.15, w=1.1, shape="round", lean=-22, mat="$paint", trim="$metal", t=.18)],
                 flaps=[dict(line=[(-1.3, 0), (1.8, 0)], start=.9, drop=[(0, 3.9), (.5, 4.1), (1, 3.9)], corner=1.0, mat="$trimmed")], girth=dict(x=1.35, w=.42), stirrup="shovel", stirrup_mat="steel wear=.4", weave="velvet"),
    mughal=dict(seat=dict(rows=_flat, mat="$velvet"), arches=[dict(x=1.6, h=1.25, w=.9, shape="peak", lean=16, mat="$velvet", trim="$metal", t=.22, knob=(.15, "$metal")), dict(x=-1.6, h=1.3, w=1.05, shape="round", lean=-22, mat="$velvet", trim="$metal", t=.2)],
                flaps=[dict(line=[(-1.2, 0), (1.7, 0)], start=.9, drop=[(0, 3.6), (1, 3.6)], corner=1.1, mat="$trimmed")], girth=dict(x=1.35, w=.42), stirrup="iron", stirrup_mat="gold", metal="gold", weave="velvet"),
    mongol=dict(seat=dict(rows=_slung, mat="$cloth", k=2.2), arches=[dict(x=1.45, h=1.75, w=1.2, shape="round", lean=6, mat="$paint", trim="silver", t=.18, face="silver"), dict(x=-1.45, h=1.35, w=1.2, shape="round", lean=-14, mat="$paint", trim="silver", t=.18)],
                flaps=[dict(line=[(-1.3, 0), (1.6, 0)], start=.95, drop=[(0, 3.3), (1, 3.3)], corner=.5, mat="$leather")], under=[dict(line=[(-2.2, 0), (2.3, 0)], drop=None, hem_z=[(0, 10.6), (1, 10.6)], mat="felt #cfc6b2", t=.12)], girth=[dict(x=1.4, w=.3), dict(x=-.6, w=.3)], stirrup="ring", colour="#b0481c", metal="silver"),
    qing=dict(seat=dict(rows=_slung, mat="$cloth", k=2.2), arches=[dict(x=1.45, h=1.5, w=1.2, shape="horseshoe", lean=8, mat="lacquer #1c1512", trim="$metal", t=.18, face="$metal"), dict(x=-1.45, h=1.2, w=1.2, shape="low", lean=-20, mat="lacquer #1c1512", trim="$metal", t=.18)],
              flaps=[dict(line=[(-1.5, 0), (1.8, 0)], start=.95, drop=[(0, 4.0), (1, 4.0)], corner=.5, mat="$leather")], under=[dict(line=[(-2.3, 0), (2.4, 0)], drop=None, hem_z=[(0, 9.7), (1, 9.7)], mat="$trimmed", t=.08)], girth=dict(x=1.3, w=.34), stirrup="ring", stirrup_mat="brass", colour="#23408a", weave="silk"),
    cossack=dict(seat=dict(rows=[(-1.45, 13.4, .7), (-1.0, 13.55, .95), (-.3, 13.25, .92), (.4, 13.2, .85), (1.0, 13.42, .8), (1.4, 13.3, .6)], mat="$leather", k=2.3), arches=[dict(x=1.5, h=1.35, w=1.1, lean=8, mat="oak", trim=None), dict(x=-1.5, h=1.25, w=1.1, lean=-12, mat="oak", trim=None)],
                 flaps=[dict(line=[(-1.2, 0), (1.5, 0)], start=.95, drop=[(0, 3.0), (1, 3.0)], corner=.5, mat="$leather")], under=[dict(line=[(-2.5, 0), (2.6, 0)], drop=None, hem_z=[(0, 10.4), (1, 10.4)], mat="$cloth", t=.12)], girth=[dict(x=1.4, w=.3), dict(x=.7, w=.3)], stirrup="ring", colour="#2f3a4a"),
    african=dict(seat=dict(rows=_deep, mat="$leather"), arches=[dict(x=1.62, h=2.35, w=.9, shape="spoon", lean=8, mat="$leather", trim="$metal", t=.22), dict(x=-1.66, h=2.5, w=1.0, shape=[(0, 1), (.3, .97), (.48, .8), (.55, .5), (.7, .28), (1, 0)], lean=-10, mat="$leather", trim="$metal", t=.2)],
                 flaps=[dict(line=[(-1.6, 0), (1.9, 0)], start=.9, drop=[(0, 3.5), (1, 3.5)], corner=.6, mat="$leather")], girth=dict(x=1.35, w=.4), stirrup="shovel", stirrup_mat="iron"),
    japanese=dict(seat=dict(rows=_slung, mat="lacquer #1c1512", k=2.4), arches=[dict(x=1.4, h=1.45, w=1.35, shape="round", lean=10, mat="lacquer #1c1512", trim="gold", t=.22), dict(x=-1.4, h=1.35, w=1.4, shape="round", lean=-12, mat="lacquer #1c1512", trim="gold", t=.22)],
                  flaps=[dict(line=[(-1.9, 0), (1.9, 0)], start=1.0, drop=[(0, 4.5), (1, 4.5)], corner=.35, mat="$leather", off=.04)], extra="japanese", girth=dict(x=1.3, w=.36, mat="silk #8a1c1c", buckles=None), stirrup="abumi", colour="#a01c1c", weave="silk"),
    plains=dict(seat=dict(rows=[(-2.0, 12.62, .9), (-1.7, 12.92, 1.5), (-.9, 12.95, 1.72), (.3, 12.9, 1.7), (1.3, 12.98, 1.5), (1.8, 12.8, .9)], mat="$leather", k=2.35), extra="plains", girth=dict(x=.3, top=12.0, w=.45, buckles=None), stirrup="wood", colour="#a8322a", bar=(.4, 1.6, 12.4)),
    pack=dict(under=[dict(line=[(-2.8, 0), (2.4, 0)], drop=None, hem_z=[(0, 10.2), (1, 10.2)], mat="$cloth", t=.18)], extra="pack", girth=[dict(x=1.2, top=12.0, w=.45), dict(x=-1.1, top=12.0, w=.45)], stirrup=False, colour="#6a5a42", weave="canvas"))


class Horse(Mount):
    SADDLES = SADDLES
    LOOSE = {"skin_ankle_%s" % k: ("skin_ball_%s" % k, 14) for k in ("FL", "FR", "BL", "BR")}
    seat = 13.15                                                # height of the seat; the game's rider sits at 13.15
    FEET = ((1.72, 3.42, 8.72), (1.42, -3.42, 8.42))            # soles of the game's rider in Cavalry_IdleE

    def hd(self, *p):
        """centimetres in the head frame (x from the poll down the face, y left, z out of the forehead) -> horse frame"""
        return headspace(p, self.o["head"])

    @property
    def rider_at(self):
        """where the rider's Figure must stand: Figure(..., at=h.rider_at)"""
        return (0, 0, (self.seat - self.low) * self.size - 13.15)

    def neck_at(self, t):
        """middle and direction of the neck at the place t: 0 withers, 1 head"""
        return NECK_O + NECK_A * (.6 + 5.6 * t) + NECK_U * (-.35 + .5 * t), NECK_A

    def hpart(self, p):
        """a part modelled in centimetres of the head frame -> horse frame"""
        return p.xf(HEAD_B * CM * self.o["head"]).move(*HEAD_O)

    # ---------------------------------------------------------------- bridle
    def bridle(self, leather=None, metal="steel", bit="curb", w=.17, noseband=True, brow=True, throat=True, cross=False, face=False, bosses=(), rosette=None, tassels=None, plume=None, halter=None, reins="neck", rein_w=.13, double=False, front=None, chain=False):
        """headstall on the horse's head. bit: curb, snaffle, ring (Mameluke), spade, bosal, war (a cord round the jaw), none; cross: straps crossed over the face; face: a strap down the face;
        bosses: places for ornaments out of "brow temple cheek nose forehead"; rosette: Part for them (default boss); tassels: colour of tassels under the throat or a list of (place in head cm, length, colour);
        plume: colour of an upright plume between the ears; halter: colour of a rope headcollar underneath; reins: neck (lying on it), hand (to the rider's left hand in Cavalry_IdleE), None; front: material of the browband"""
        lt = leather or self.leather
        H = self.hd
        k = dict(t=.04, mat=lt, taut=10, label="bridle", on=self.s)
        L = lambda *q: [H(*p) for p in q]
        crown = L((47.5, 5.2, -12.3), (36, 6.6, -11.8), (25, 8.4, -11.2), (14, 8.4, -9.4), (5, 7.0, -6.4), (-1.2, 4.6, -1.8), (-2.6, 0, .4))
        mir = lambda P: [p * (1, -1, 1) for p in P[::-1]]
        if halter:
            for q in (crown[:-1] + [crown[-1] + self.hd(-1, 0, 0) - self.hd(0, 0, 0)] + mir(crown[:-1]), ):
                P, _ = self.way(q, .06, 60, 8, on=self.s)
                self.put(rope(P + (0, 0, .0), .045, 3, None, 5, halter), "bridle")
        if bit != "war":
            self.strap(crown + mir(crown[:-1]), w, n=66, **k)
        if brow and bit != "war":
            q = L((5.6, 7.2, -6.2), (8.6, 6.4, -1.6), (9.8, 0, 1.6))
            self.strap(q + mir(q[:-1]), w * 1.1, n=26, **{**k, "mat": front or lt}, off=.03)
        if throat and bit != "war":
            q = L((3.6, 6.9, -6.8), (3.2, 7.2, -14), (5.6, 5.6, -22), (9.0, 0, -28))
            self.strap(q + mir(q[:-1]), w * .75, n=34, **k)
        if noseband:
            P = self.belt(H(41, 0, -8), HEAD_B @ np.array([1, 0, .12]), w * 1.1, .04, lt, .025, "bridle", 34, on=self.s)
        if cross:
            q = L((16, 8.4, -9.6), (22, 5.4, .2), (31, 0, .4), (40.6, -4.6, -6))
            for sg in (1, -1):
                self.strap([p * (1, sg, 1) for p in q], w * .9, n=24, **k, off=.03)
        if face:
            self.strap(L((9.6, 0, 1.6), (24, 0, 1.2), (41, 0, -2)), w * .9, n=16, **k, off=.03)
        # ---- buckles on the cheek pieces and ornaments
        d = HEAD_B[:, 0] * (-1, 1, 1)
        if bit not in ("war", "bosal"):
            self.lay(buckle(w, None, .018, metal, lt), H(30, 7.4, -11.6), HEAD_B[:, 0], .05, "bridle", both=True, on=self.s)
        at = dict(brow=(5.4, 7.3, -6.2), temple=(7.6, 6.8, -3.2), cheek=(15, 8.6, -9.6), nose=(41, 5.6, -10), forehead=(15, 0, 2))
        for b in (bosses.split() if isinstance(bosses, str) else bosses):
            self.lay(rosette or boss(.12, .06, metal), H(*at[b]), HEAD_B[:, 0], .06, "bridle", both=b != "forehead", on=self.s)
        # ---- bit
        x0, y0, z0 = 50.4, 5.5 * self.o["muzzle"] + .3, -12.9
        ends = (x0 + 1, y0 + .9, z0 - 1.5)
        out = []
        if bit in ("curb", "ring", "spade"):
            q = path([(-5.2, 0, 1.2), (-2.6, 0, .2), (0, 0, 0), (3.2, 0, -1.8), (6.5, 0, -1.2), (10.5, 0, -3.6)], 14)
            sh = tube(q, np.interp(np.linspace(0, 1, 14), [0, .35, 1], [.32, .5, .3]), 7, metal) + wire_ring(1.0, .24, metal, seg=12).move(-6.0, 0, 1.5) + wire_ring(1.1, .24, metal, seg=12).move(11.4, 0, -4.0)
            sh += boss(1.7, .8, metal, seg=16).rot("x", -90).move(0, .4, 0)
            out = [sh.move(x0, y0, z0), sh.scale((1, -1, 1)).move(x0, -y0, z0), cyl(.45, 2 * y0, 8, metal, "y").move(x0, -y0, z0)]
            if bit == "ring":
                out.append(tube(np.stack([np.zeros(24), np.cos(np.linspace(0, 2 * np.pi, 24, endpoint=False)) * 5.4, -3.4 + np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False)) * 5.0], 1), .3, 6, metal, closed=True).move(x0 + 1, 0, z0))
            else:
                a = np.linspace(-1, 1, 23)
                out.append(chainlinks(np.stack([x0 - 1.5 + 0 * a, a * (y0 - .1), z0 - 6.4 * np.sqrt(1 - a * a * .96)], 1), .55, .13, metal))
            ends = (x0 + 12.2, y0 + .1, z0 - 4.6)
        elif bit == "snaffle":
            r = wire_ring(2.9, .3, metal, seg=18)
            out = [r.move(x0 + .4, y0, z0 - .6), r.move(x0 + .4, -y0, z0 - .6), cyl(.5, 2 * y0, 8, metal, "y").move(x0, -y0, z0)]
            ends = (x0 + 1.6, y0 + .3, z0 - 3.1)
        elif bit == "bosal":
            P = self.belt(H(44, 0, -8), HEAD_B @ np.array([1, 0, .25]), .16, .10, "leather #7a5a38 wear=.6", .03, "bridle", 34, on=self.s)
            ends = (49, 1.2, -21)
            out = [ball(1.7, "leather #7a5a38", 12).move(49.5, 0, -20.5)]
        elif bit == "war":
            P = self.belt(H(47, 0, -12), HEAD_B @ np.array([1, 0, .25]), .09, .07, "rope #6b4a2e", .02, "bridle", 34, on=self.s)
            ends = (49.5, 3.0, -17)
        if out:
            self.put(self.hpart(join(out)), "bits", "skin_head")
        if chain:
            pass
        # ---- plume, tassels
        if plume:
            self.plume(plume)
        if tassels:
            for p, l, c in (tassels if isinstance(tassels, (list, tuple)) else [((13, 1.2, -28.5), 1.3, tassels), ((5.0, 7.9, -7.6), .8, tassels), ((5.0, -7.9, -7.6), .8, tassels)]):
                q = snap(self.s, [H(*p)], .06)[0]
                self.put(tassel(l, .11, c, metal, seed=int(abs(p[1]) * 9)).move(*q), "bridle", "skin_head")
        self.bit_end = H(*ends)
        if reins:
            self.reins(reins, rein_w, lt)
        return self

    def reins(self, to="neck", w=.13, mat=None, start=None, both=True, knot=True):
        """reins from the bit; to: neck (looped over the neck in front of the saddle), hand (to the rider's left hand in Cavalry_IdleE) or a point"""
        a = np.array(self.bit_end if start is None else start, float)
        end = [(3.3, .62, 13.3), (2.75, 0, 13.55)] if isinstance(to, str) and to == "neck" else [(3.1, .6, 13.7), np.array((1.72, 1.32, 14.95)) if isinstance(to, str) else np.array(to, float)]
        for sg in ((1, -1) if both else (1,)):
            e = [np.array(q, float) * (1, sg, 1) for q in [(6.3, 1.02, 12.15), (4.6, 1.1, 12.7), end[0]]] + [np.array(end[1], float) * (1, 1, 1)]
            P = path([a * (1, sg, 1), a * (.5, sg * .5, .5) + e[0] * .5 + (0, sg * .05, -.3)] + e, 54)
            for _ in range(26):
                P = P + slope(self.sd, P, .06) * np.maximum(.06 - self.sd(P), 0)[:, None]
                P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            n = slope(self.s, P, .1)
            t = np.linspace(0, 1, len(P))
            N = unit(n * sstep(t, .25, .5)[:, None] + np.array([0, sg * 1.0, .25]) * (1 - sstep(t, .25, .5))[:, None])
            q = band(P, N, w, .035, mat or self.leather, both=True)
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            lie = np.nonzero(self.s(P) < .2)[0]
            k = L[lie[0]] if len(lie) else L[-1] * .5
            h = np.clip(1 - L / k, 0, 1)
            W = self.weights(P[lie] if len(lie) else P)
            i = np.clip(np.arange(len(P)) - (lie[0] if len(lie) else 0), 0, len(lie) - 1 if len(lie) else len(P) - 1)
            r = len(q.v) // len(P)
            q.w = {b: np.repeat(v[i] * (1 - h), r) for b, v in W.items()}
            q.w["skin_head"] = q.w.get("skin_head", 0) + np.repeat(h, r)
            self.put(q, "reins")
        return self

    def plume(self, c="#b01818", h=2.0, metal="brass", kind="feather"):
        """upright plume between the ears"""
        r = np.random.default_rng(4)
        n = 46
        t = np.linspace(0, 1, 7)
        a = r.uniform(0, 2 * np.pi, n)
        f = r.uniform(.2, 1, n)
        P = np.stack([(np.cos(a) * f)[:, None] * (.05 + .3 * t + .25 * t ** 3) - .35 * t ** 2, (np.sin(a) * f)[:, None] * (.05 + .28 * t + .2 * t ** 3), .22 + h * t * r.uniform(.8, 1, n)[:, None] - .25 * f[:, None] * t ** 4], -1)
        p = locks(P, r.uniform(.12, .22, n), .3, "wool " + c if c.startswith("#") else c, up=np.stack([np.cos(a), np.sin(a), 0 * a], 1)[:, None] + 0 * P, tint=r.uniform(-.2, .2, n), tip=.3)
        p.at.pop("tint")
        p = p + lathe([(.10, 0), (.12, .05), (.07, .1), (.09, .22), (.13, .3), (.02, .31)], 14, metal)
        return self.put(p.move(*snap(self.s, [self.hd(3.4, 0, .5)], -.02)[0]), "bridle", "skin_head")

    # ---------------------------------------------------------------- girth, breast strap, crupper
    def girth(self, x=1.75, top=11.0, w=.42, t=.05, mat=None, off=.02, slant=0.0, buckles=None, label="girth"):
        """band under the belly from saddle to saddle"""
        P, N = self.loop((x, 0, 9.6), (1, 0, slant), off, 64)
        k = np.nonzero(P[:, 2] < top)[0]
        c = np.nonzero(np.diff(k) > 1)[0]
        k = np.roll(k, -(c[0] + 1)) if len(c) else k
        self.put(band(P[k], N[k], w, t, mat or self.leather), label)
        e = unit(np.cross(np.gradient(P[k], axis=0), N[k])) * w * .4
        self.cover(np.stack([P[k] - e, P[k], P[k] + e], 1), t, "strap")
        if buckles:
            i = k[2] if P[k[2], 1] > 0 else k[-3]
            self.lay(buckle(w * .8, None, .024, buckles, mat or self.leather), P[i] * (1, 1, 1), (0, 0, 1), off + t, label, both=True)
        return self

    def breast(self, start=(1.5, 1.75, 11.0), y=9.55, w=.24, mat=None, ornament=None, fork=True, neck=False, tassels=None, label="harness", off=.03, metal="brass"):
        """breast strap from the saddle round the chest; fork: strap between the forelegs to the girth; neck: strap over the withers; ornament: Part at the middle; tassels: (colour, number, length)"""
        q = [np.array(start, float), np.array((3.4, 1.82, (start[2] + y) / 2 + .25)), np.array((4.75, 1.25, y + .1)), np.array((5.45, 0, y))]
        P = self.strap(q + [p * (1, -1, 1) for p in q[:-1][::-1]], w, .05, mat, off, label, n=60, taut=30)
        c = P[np.abs(P[:, 1]).argmin()]
        if fork:
            self.strap([c, (4.9, 0, 8.2), (3.8, 0, 7.05), (2.2, 0, 6.72)], w * .85, .045, mat, off, label, n=24)
        if neck:
            i = [k for k in range(len(P)) if abs(P[k, 1] - 1.35) < .12][-1]
            a = P[i]
            self.strap([a, (3.6, 1.25, 11.6), (3.0, .6, 12.75), (2.9, 0, 12.95), (3.0, -.6, 12.75), (3.6, -1.25, 11.6), a * (1, -1, 1)], w * .85, .045, mat, off, label, n=44)
        if ornament is not None:
            self.lay(ornament, c, (0, 0, -1), off + .05, label)
        if tassels:
            tc, n, l = tassels
            for i in np.linspace(8, len(P) - 9, n).round().astype(int):
                e = P[i] + slope(self.s, P[i:i + 1])[0] * .09 - (0, 0, w * .4)
                g = tassel(l, .10, tc, metal, i)
                g.w = {b: np.full(len(g.v), v[0]) for b, v in self.weights(P[i:i + 1]).items()}
                self.put(g.move(*e), label)
        return P

    def crupper(self, start=(-1.7, 0, 12.6), w=.2, mat=None, sides=0, label="harness", off=.03, tassels=None, metal="brass", hang=.9):
        """strap along the croup and round the root of the tail. sides: number of cross straps hanging over the croup (Oriental harness)"""
        a = np.linspace(-.15 * np.pi, 1.15 * np.pi, 15)
        self.strap([start, (-3.2, 0, 12.6), (-4.8, 0, 12.4), (-5.75, 0, 11.95)], w, .045, mat, off, label, n=26, taut=6)
        lp = np.stack([-5.95 - .42 * np.sin(a) - .12 * np.sin(a) ** 2, .30 * np.cos(a), 11.72 - .42 * np.sin(a)], 1)
        p = tube(lp, .07, 7, mat or self.leather)
        self.put(p, label, {"skin_pelvis": .6, "skin_tail1": .4})
        for i in range(sides):
            x = -3.3 - 1.5 * i
            for sg in (1, -1):
                P = self.strap([(x, 0, 12.6), (x - .25, sg * 1.2, 12.0), (x - .45, sg * 1.95, 10.9), (x - .5, sg * 2.05, 10.9 - hang)], w * .9, .04, mat, off + .02, label, n=18, taut=6)
                if tassels:
                    self.put(tassel(.8, .1, tassels, metal, i).move(*(P[-1] + (0, sg * .05, .05))), label, "skin_pelvis")
        return self

    # ---------------------------------------------------------------- horse armour
    def neck_cloth(self, mat, t0=.45, t1=6.5, drop=((0, 4.6), (.5, 3.6), (1, 2.7)), t=.08, off=.06, label="armour", **kw):
        """cloth over the neck from the crest down both sides. t0, t1: places along the neck (0 withers, 7.3 poll); drop: length of the sides from the withers to the head. -> its grid of points"""
        C = crest(self.s, t0, t1, 24)
        return self.cloth([(*c, 0) for c in C], list(drop), mat, t, off=off, label=label, **{"nu": 30, "nv": 20, "folds": .03, "flare": .02, **kw})

    def trapper(self, mat, hem_z=5.6, rear=-5.55, front=3.55, t=.08, off=.06, label="armour", round_=72, **kw):
        """cloth that goes round the whole body from the tail to the breast. hem_z: height of its edge or rows (place 0 tail - 1 breast, height)"""
        h = hem_z if not np.isscalar(hem_z) else [(0, hem_z), (1, hem_z)]
        ln = [(rear, round_), (rear + .5, round_ * .72), (rear + 1.3, round_ * .30), (rear + 2.4, 0), (front - 2.2, 0), (front - 1.1, -round_ * .30), (front - .4, -round_ * .70), (front, -round_)]
        return self.cloth(ln, None, mat, t, hem_z=h, off=off, label=label, **{"nu": 64, "nv": 30, "folds": .10, "wave": 1.5, "flare": .03, **kw})

    def hood(self, mat, x0=2.0, x1=47.0, open_=118, t=.05, off=.05, trim=None, eyes=True, label="armour", nx=24, na=27):
        """cover of the head from the forehead to the nose. open_: degrees it goes down on each side (or rows (x in head cm, degrees)); eyes: holes with a rim; trim: material of the rims. -> grid of points"""
        k = self.o["head"]
        X = np.linspace(x0, x1, nx)
        A = np.full(nx, float(open_)) if np.isscalar(open_) else np.interp(X, *np.array(open_, float).T)
        F = np.linspace(-1, 1, na)
        c = np.stack([X, 0 * X, np.interp(X, [0, 20, 45, 60], [-6.5, -7.0, -8.2, -9.5])], 1)
        d = np.stack([0 * F, 0 * F, 0 * F], 1)
        a = np.radians(A[:, None] * F)
        D = np.stack([0 * a, np.sin(a), np.cos(a)], -1) @ HEAD_B.T
        O = np.repeat(np.array([headspace(q, k) for q in c])[:, None], na, 1)
        P = ray(self.now(("reins",)), O.reshape(-1, 3), D.reshape(-1, 3), 2.2, off).reshape(nx, na, 3)
        for _ in range(3):                                      # tight over the hollows
            Q = P.copy()
            Q[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            Q[:, 1:-1] = Q[:, 1:-1] * .5 + (Q[:, :-2] + Q[:, 2:]) * .25
            q = Q.reshape(-1, 3)
            P = (q + slope(self.s, q) * np.maximum(off - self.s(q), 0)[:, None]).reshape(P.shape)
        G = P[:, ::-1]
        p = sheet(G, t, mat, 0, np.stack(np.broadcast_arrays(X[:, None] * CM, (a * .55)[:, ::-1]), -1))
        if eyes:
            r = 4.1 * CM * k
            for sg in (1, -1):
                e = headspace(EYE * (1, sg, 1) + EN * (1, sg, 1) * 2.2, k)
                p = p.keep(np.linalg.norm(p.centers() - e, axis=1) > r)
                u, w = HEAD_B @ (EF * (1, sg, 1)), HEAD_B @ (EU * (1, sg, 1))
                b = np.linspace(0, 2 * np.pi, 30, endpoint=False)
                R = snap(self.s, e + (np.cos(b)[:, None] * u * 1.06 + np.sin(b)[:, None] * w) * r, off + t * .5)
                self.put(tube(R, .062, 7, trim or mat, closed=True), label, "skin_head")
        self.put(p, label, "skin_head")
        if trim:
            for q in (G[0], G[-1], G[:, 0], G[:, -1]):
                self.put(tube(path(q, 40), .045, 6, trim), label, "skin_head")
        return P

    def chanfron(self, mat="steel wear=.4", trim="brass", spike=None, boss_="brass", ridge=True, plume=None, short=False):
        """plate for the front of the head; spike: length of a point on the forehead; short: ends above the nose"""
        P = self.hood(mat, 3.0, 34.0 if short else 50.0, [(0, 66), (10, 82), (15, 70), (22, 44), (28, 58), (36, 80), (50, 58)], .05, .07, trim, False)
        c = P[:, P.shape[1] // 2]
        n = slope(self.s, c)
        if ridge:
            self.put(tube(c + n * .06, np.interp(np.linspace(0, 1, len(c)), [0, .5, 1], [.05, .06, .03]), 6, mat), "armour", "skin_head")
        i = int(np.argmin(np.abs(np.linspace(3, 34 if short else 50, len(c)) - 14)))
        if boss_:
            self.lay(boss(.36, .12, boss_, petals=8, seg=32), c[i], HEAD_B[:, 0], .13, "armour", "skin_head", on=self.s)
        if spike:
            self.lay(lathe([(.10, 0), (.09, .1), (.05, spike * .5), (.0, spike)], 12, mat), c[i], HEAD_B[:, 0], .2, "armour", "skin_head", on=self.s)
        if plume:
            self.plume(plume)
        return P

    def barding(self, kind="quilt", colour=None, second=None, hem_z=5.4, neck=True, head=True, trim=None, **kw):
        """armour for the whole horse, put on before the saddle. kind: quilt (thick patterned quilts of the Sudan), mail, lamellar (laced plates on cloth), studs (brigandine), cloth (caparison).
        colour, second: main colour and lining or lacing; hem_z: height of the lower edge; kw: border, pattern, size, thread ... for fabric or plates"""
        c = colour or dict(quilt="#a8322a", mail="#8d9095", lamellar="lacquer #1c1512", studs="#23408a", cloth="#23408a")[kind]
        d = second or dict(quilt="#d9c9a0", mail="#7a1f1f", lamellar="#8a1c1c", studs="#c79a45", cloth="#c8a04a")[kind]
        if kind == "quilt":
            m = fabric(c, "cotton", pattern=kw.get("pattern", dict(kind="patchwork", size=.95, colours=[c, d, "#26406e", "#d8a33a", "#2b2320"])), quilt=kw.get("quilt", dict(size=.48, shape="square", thread="#e6dcc4")), border=kw.get("border", [(0, .14, d)]), dirt=.35)
            th = .20
        elif kind == "mail":
            m, th = mail(c, **{k: v for k, v in kw.items() if k in ("size", "under")}), .06
        elif kind == "studs":
            m, th = fabric(c, kw.get("weave", "silk"), pattern=kw.get("pattern"), border=kw.get("border", [(.0, .12, "#1f1a17"), (.12, .24, d)]), dirt=.15), .12
        elif kind == "lamellar":
            m, th = fabric(d, "wool", border=[(.0, .12, "#1f1a17")], dirt=.25), .07
        else:
            m, th = fabric(c, kw.get("weave", "wool"), border=kw.get("border", [(.08, .34, d)]), pattern=kw.get("pattern"), dirt=.2), .06
        G = [self.trapper(m, hem_z, t=th, folds=.10 if kind in ("quilt", "cloth") else .05)]
        if neck:
            G.append(self.neck_cloth(m, t=th))
        if head:
            self.hood(m, trim=trim or ("wool " + d if d.startswith("#") else d), t=min(th, .09), eyes=True, open_=[(0, 128), (30, 122), (47, 96)])
        if kind in ("lamellar", "studs"):
            for g in G:
                n = g.shape[1]
                for h in ((g[:, n // 2:], g[:, :n // 2 + 1][:, ::-1])):
                    if kind == "lamellar":
                        self.put(plates(h, kw.get("w", .46), kw.get("h", .62), .045, c, "silk " + d if d.startswith("#") else d, off=th + .01), "armour")
                    else:
                        a, b = np.gradient(h, axis=0), np.gradient(h, axis=1)
                        nn = unit(np.cross(a, b)).reshape(h.shape)
                        nn = nn * np.sign((nn * (h - h.mean((0, 1)))).sum())
                        i, j = [q.ravel() for q in np.meshgrid(np.arange(1, h.shape[0] - 1, 2), np.arange(1, h.shape[1] - 1, 2), indexing="ij")]
                        self.put(rivets(h[i, j] + nn[i, j] * (th + .005), .075, d if not d.startswith("#") else "brass", nn[i, j]), "armour")
        return self

    # ---------------------------------------------------------------- saddles
    ARCH = dict(round=[(0, 1), (.3, .965), (.55, .8), (.8, .45), (1, .0)], peak=[(0, 1), (.10, .88), (.25, .62), (.5, .38), (.8, .16), (1, 0)], flat=[(0, 1), (.45, .97), (.72, .82), (.9, .45), (1, .0)],
                spoon=[(0, 1), (.15, .98), (.24, .86), (.27, .62), (.33, .40), (.55, .24), (.8, .12), (1, 0)], horseshoe=[(0, .92), (.2, 1.0), (.45, .93), (.7, .62), (.88, .25), (1, 0)], low=[(0, 1), (.4, .9), (.7, .55), (1, 0)])

    def back(self, x, y=0.0, off=0.0):
        """height of the back with all that lies on it (without arches and rolls) at x"""
        x, y = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)))
        return ray(self.now(("arch", "roll")), np.stack([x, y, np.full(len(x), 10.2)], 1), (0, 0, 1), 8.0)[:, 2] + off

    def arch(self, x, h=1.2, w=1.3, t=.16, shape="round", lean=0, mat="walnut", trim=None, off=.0, foot=.14, label="saddle", knob=None, face=None, cut=None):
        """wooden arch across the back: pommel or cantle. h: height over the back, w: half width, t: thickness, lean: degrees to the front, shape: ARCH or own rows (place 0-1 from the middle, height 0-1);
        trim: material of the edge; knob: (radius, material) on top; face: material of an inlay plate in front and behind"""
        y = np.linspace(-w, w, 33)
        zb = self.back(np.full(33, float(x)), y, off)
        zc = zb[16]
        R = np.array(self.ARCH[shape] if isinstance(shape, str) else shape, float)
        q = np.abs(y) / w
        hq = np.interp(q, *spline_table(R, 60).T)
        zo = (zc + foot + h * hq) * (1 - q ** 4) + (zb + foot) * q ** 4
        zo = np.maximum(zo, zb + foot * .8)
        o = np.r_[np.c_[y, zo], np.c_[y, zb][::-1]]
        p = plate(o, t, mat, plane="yz", bevel=min(.05, t * .3))
        if trim:
            p = p + tube(np.c_[np.zeros(33), y, zo], t * .30, 7, trim)
        if face:
            i = slice(3, 30)
            c = np.r_[np.c_[y[i] * .86, zc + (zo[i] - zc) * .84], np.c_[y[i] * .86, zb[i] + (zo[i] - zb[i]) * .28][::-1]]
            p = p + plate(c, t + .035, face, plane="yz", bevel=.012)
        if knob:
            p = p + lathe([(knob[0] * .5, -.12), (knob[0] * .45, 0), (knob[0] * .75, knob[0] * .25), (knob[0], knob[0] * .8), (knob[0] * .8, knob[0] * 1.45), (.0, knob[0] * 1.7)], 18, knob[1]).move(0, 0, zo[16])
        k = math.tan(math.radians(lean))
        p = p.bend(lambda v: v + np.c_[(v[:, 2] - zc) * k, 0 * v[:, :2]]).move(x, 0, 0)
        self.put(p, label, self.BACK)
        T = np.stack([x + (zo - zc) * k, y, zo], 1)[2:-2:3]
        self.bulk(lambda Q: np.min([np.linalg.norm(Q - v, axis=1) for v in T], 0) - t * .6, "arch")
        return np.array([x + (zo[16] - zc) * k, 0, zo[16]])

    def pad(self, rows, mat="leather #6a4326", off=.02, k=2.6, h=.13, cuts=None, label="saddle", bulk=True, lo=.9, on=None):
        """solid cushion or saddle seat that fits the back. rows: (x, height of its top over the ground, half width, bulge 1.6 roof - 2 round - 3 flat); cuts(sculpt): own changes to its shape"""
        R = np.array([tuple(r) + (k,) * (4 - len(r)) for r in rows], float)
        f = on or self.now()
        z = ray(f, np.c_[R[:, 0], 0 * R[:, 0], 0 * R[:, 0] + 10.2], (0, 0, 1), 8.0)[:, 2]
        s2 = Flesh()
        s2.prof(np.c_[R[:, 0], z - lo, R[:, 1], R[:, 2], np.zeros(len(R)) + .02, R[:, 3], np.full(len(R), 2.0)], "t lo hi w mid nt nb", k=.02)
        if cuts:
            cuts(s2)
        s2.add(lambda P: f(P) - off, k=.04, mode="cut", box=(R[:, [0, 2, 1]].min(0) * 0 - 9, np.full(3, 16.0)))
        p = s2.skin(h, mat=mat)
        self.put(p, label, self.BACK)
        if bulk:
            self.bulk(s2, "seat")
        return p

    def holsters(self, mat=None, cap=None, at=(2.35, 1.35, 12.75), to=(3.0, 1.95, 10.6), r=.40, butt=False, lace=None, metal="brass"):
        """pair of pistol holsters in front of the saddle. cap: material of round covers; butt: pistol butts look out"""
        m = mat or self.leather
        for sg in (1, -1):
            a, b = np.array(at) * (1, sg, 1), np.array(to) * (1, sg, 1)
            for _ in range(5):
                for q in (a, b):
                    e = max(0, (r if q is a else r * .7) + .06 - float(self.sd(q[None])[0]))
                    q += slope(self.sd, q[None], .1)[0] * e
            L = np.linalg.norm(b - a)
            o = lathe([(.0, -.02), (r * .52, 0), (r * .60, .08), (r * .74, L * .4), (r * .96, L * .8), (r, L), (r * .9, L), (r * .9, L - .1)][::1], 18, m)
            o = o + tube(ring(18, r * .60)[:, [0, 1, 1]] * (1, 1, 0) + (0, 0, .1), .035, 6, metal, closed=True)
            if cap:
                o = o + lathe([(r * 1.25, L * .62), (r * 1.3, L * .75), (r * 1.22, L * .96), (r * .92, L * 1.12), (r * .45, L * 1.2), (0, L * 1.22)], 22, cap)
                if lace:
                    for z, k in ((L * .66, 1.29), (L * .80, 1.30)):
                        o = o + tube(ring(22, r * k)[:, [0, 1, 1]] * (1, 1, 0) + (0, 0, z), .04, 6, lace, closed=True)
            elif butt:
                o = o + sweep(path([(0, 0, L - .3), (.02, 0, L + .25), (-.16, 0, L + .62), (-.30, 0, L + .82)], 10), ring(12, .13), "walnut", up=(1, 0, 0), scale=np.interp(np.linspace(0, 1, 10), [0, .6, .85, 1], [1, 1, 1.35, 1.0])) + ball(.15, metal, 12).move(-.31, 0, L + .84)
            z = unit(a - b)
            x = unit(np.cross((0, 1.0, 0), z))
            p = o.xf(np.stack([x, np.cross(z, x), z], 1)).move(*b)
            self.put(p, "saddle", self.BACK)
            self.bulk(lambda Q, a=a.copy(), b=b.copy(): capsule(Q, a, b, r * (1.3 if cap else 1.0), r * .7), "holster")
        if not cap or True:
            self.strap([np.array(at) + (0, .0, .25), (at[0] - .15, 0, 13.0), np.array(at) * (1, -1, 1) + (0, 0, .25)], .3, .05, m, .03, "saddle", n=20, bone=self.BACK)
        return self

    def sheepskin(self, line=(-2.0, 2.0), hem_z=10.6, c="#d9d2c0", tufts=760, teeth=None, l=.30, under=None, off=.03, label="cloth", **kw):
        """fleece over the saddle. teeth: colour of a saw-tooth cloth edge below it"""
        rows = hem_z if not np.isscalar(hem_z) else [(0, hem_z + .5), (.15, hem_z), (.85, hem_z), (1, hem_z + .5)]
        ln = [(line[0], 0), (line[1], 0)] if np.isscalar(line[0]) else line
        if teeth:
            self.cloth(ln, None, fabric(teeth, "felt", hemline=False), .04, hem_z=[(a, z - .22) for a, z in rows], off=off, folds=0, label=label, **kw)
        return self.cloth(ln, None, fabric(c, "fleece", dirt=.35, hemline=False), .13, hem_z=rows, off=off + .04, folds=.03, label=label, fur=dict(n=tufts, l=l, w=.10, mat=fabric(c, "fleece", hemline=False), curl=.6, lift=.35), **kw)

    def lariat(self, at=(1.7, -1.75, 12.0), r=.85, mat="rope #a58a5c", turns=5, side=None):
        """coiled rope hanging at the pommel"""
        a = np.linspace(0, turns * 2 * np.pi, turns * 22)
        g = np.random.default_rng(3)
        w = np.interp(a, np.linspace(0, a[-1], turns * 3), g.uniform(-.12, .12, turns * 3))
        P = np.stack([np.sin(a) * (r * .72 + w * .6), .12 * np.sin(a * 1.7) * .4 + w * .4, np.cos(a) * (r + w) - r], 1)
        M = self.at_skin(np.array(at) + (0, 0, -r), (1, 0, 0), .14, self.sd)
        n = M[:3, 2] * (1, 1, .3)
        n = unit(n)
        x = unit(np.cross(n, (0, 0, 1.0)))
        P = P @ np.stack([x, n, np.cross(x, n)], 0) + M[:3, 3] + (0, 0, r)
        for _ in range(3):
            P = P + slope(self.sd, P, .1) * np.maximum(.06 - self.sd(P), 0)[:, None]
        self.put(rope(P, .055, 3, None, 5, mat), "load", self.BACK)
        return self

    def saddle(self, style="hussar", colour=None, leather=None, metal=None, stirrup=None, hang=None, girth=True, **o):
        """builds a whole saddle with girth and stirrups. style: hussar, dragoon, english, mcclellan, stock, charro, gaucho, turkish, moroccan, persian, mughal, mongol, qing, cossack, african, japanese, plains, pack.
        colour: cloth or paint of its main parts; stirrup: kind (False = none); hang: length of the leathers for a horse without rider (None: at the feet of the game's rider)"""
        c = dict(self.SADDLES[style])
        c.update(o)
        lt = leather or c.get("leather") or self.leather
        me = metal or c.get("metal", "brass")
        col = colour or c.get("colour", "#7a1f1f")
        P = lambda k: c.get(k)
        val = {"$leather": lt, "$metal": me, "$cloth": fabric(col, c.get("weave", "wool"), dirt=.3), "$velvet": fabric(col, "velvet", dirt=.15), "$paint": "paint %s wear=.35" % col, "$trimmed": fabric(col, c.get("weave", "velvet"), border=[(.06, .16, "gold")], dirt=.15), **{k: v(col) if callable(v) else v for k, v in c.get("vals", {}).items()}}
        sub = lambda x: val.get(x, x) if isinstance(x, str) else tuple(sub(y) for y in x) if isinstance(x, tuple) else x
        fix = lambda d: {k: sub(v) for k, v in d.items()}
        for d in P("under") or ():
            self.cloth(**fix(d))
        g = P("girth") if girth is True else girth
        if g:
            for d in (g if isinstance(g, (list, tuple)) else [g]):
                self.girth(**{"mat": lt, "buckles": None, "top": 12.1, **fix(d)})
        base = self.now()
        tops = [self.arch(**fix(d)) for d in P("arches") or ()]
        if P("seat"):
            self.pad(**fix(P("seat")), on=base)
        for d in P("flaps") or ():
            self.cloth(**{"label": "saddle", "folds": 0, "t": .07, "off": .03, "hem": .12, "nu": 26, "nv": 16, "both": True, "bone": self.BACK, "on": base, **fix(d)})
        for d in P("over") or ():
            self.cloth(**{"bone": None, **fix(d)})
        if P("extra"):
            getattr(self, "_" + c["extra"])(lt, me, col, tops)
        k = P("stirrup") if stirrup is None else stirrup
        if k:
            self.stirrups(k, sub(P("stirrup_mat")), lt, start=P("bar") or (.75, 1.5, 12.35), hang=hang)
        self.saddle_tops = tops
        return self

    # ---- special parts of some saddles
    def _mcclellan(self, lt, me, col, tops):
        for x, z in ((1.42, 13.02), (-1.52, 12.98)):
            for y in (.62, -.62):
                self.lay(boss(.09, .03, me, False, seg=12), (x, y, z), (0, 0, 1), .02, "saddle", self.BACK, on=self.sd)
        self.lay(plate([(-.16, .2), (.16, .2), (.16, -.02), (0, -.22), (-.16, -.02)], .03, me, plane="xy", bevel=.008), (1.9, 0, 13.2), (0, 1, 0), .0, "saddle", self.BACK, on=self.sd)
        for sg in (1, -1):                                                                              # quarter straps to a ring
            e = np.array((.55, 2.33 * sg, 9.9))
            self.lay(wire_ring(.2, .035, me).rot("x", 90), e, (1, 0, 0), .08, "girth")
            for x in (1.35, -1.25):
                self.strap([(x, .95 * sg, 12.9), ((x + .55) / 2 + .1, 1.95 * sg, 11.6), e + (.12 * np.sign(x), 0, .14)], .2, .045, lt, .03, "girth", n=20, on=self.sd)

    def _stock(self, lt, me, col, tops, cap=.30, tall=.95):
        z = self.back(1.45)[0] - .1
        horn = lathe([(.24, -.35), (.17, 0), (.135, .3), (.14, .5), (.2, .62), (cap * .97, .68), (cap, .74), (cap * .9, .80), (.0, .83)], 22, lt).scale((1, 1, tall)).rot("y", 14)
        self.put(horn.move(1.52, 0, z), "saddle", self.BACK)
        con = boss(.17, .035, me, petals=10)
        for x, y, h in ((1.35, 1.35, 12.1), (-1.45, 1.35, 12.1), (-2.45, 1.75, 11.3), (1.75, 1.7, 11.35)):
            self.lay(con, (x, y, h), (1, 0, 0), .10, "saddle", self.BACK, both=True, on=self.sd)
            for sg in (1, -1):                                                                          # saddle strings
                q = snap(self.sd, [(x, y * sg, h)], .14)[0]
                for k in (-.05, .06):
                    t = np.linspace(0, 1, 8)
                    g = np.stack([q[0] + k * (1 + 2 * t), q[1] + sg * .06 * np.sin(t * 3), q[2] - 1.35 * t], 1)
                    g = snap_side(self.sd, g, .03, sg)
                    self.put(band(g, np.tile([0, sg, .2], (8, 1)), .055, .025, lt, both=True), "saddle", self.BACK)

    def _charro(self, lt, me, col, tops):
        self._stock(lt, me, col, tops, .52, .85)

    def _gaucho(self, lt, me, col, tops):
        self.sheepskin((-1.95, 1.95), 10.9, col if col != "#7a1f1f" else "#d5cbb5", 560)
        self.bulk(lambda Q, f=self.now(): f(Q) - .30, "pad")
        P, N = self.loop((.35, 0, 9.6), (1, 0, 0), .05, 72)
        k = np.nonzero(P[:, 2] > 8.2)[0]
        c = np.nonzero(np.diff(k) > 1)[0]
        k = np.roll(k, -(c[0] + 1)) if len(c) else k
        self.put(band(P[k], N[k], .75, .05, lt), "girth", None)
        self.girth(.35, 8.6, .55, mat=lt, buckles=None)
        for sg in (1, -1):
            self.lay(wire_ring(.24, .04, me).rot("x", 90), (.35, 2.3 * sg, 8.5), (1, 0, 0), .1, "girth")

    def _japanese(self, lt, me, col, tops):
        for x in (1.32, -1.28):
            self.lay(boss(.2, .03, "gold", petals=5), (x + (.2 if x > 0 else -.2), 0, 13.6), (0, 1, 0), .02, "saddle", self.BACK, on=self.sd)
        a = [np.array(t) for t in tops]
        for sg in (1, -1):                                                                              # tied silk cords
            self.put(rope(path([a[0] + (.02, sg * .5, -.35), (0, sg * .95, 12.95), a[1] + (.02, sg * .5, -.35)], 20), .05, 3, None, 5, "silk " + col), "saddle", self.BACK)

    def _plains(self, lt, me, col, tops):
        for x, sx in ((1.55, 1), (-1.75, -1)):                                                              # beaded corners with fringes
            for sg in (1, -1):
                c = np.array((x * .86, 1.55 * sg, 12.3))
                q = plate(ring(20, .40), .04, fabric(col, "cotton", pattern=dict(kind="kilim", size=.22, colours=[col, "#e8e0cc", "#26406e", "#c8a040"]), hemline=False), plane="xy", bevel=.01)
                M = self.at_skin(c, (1, 0, 0), .02, self.sd)
                self.put(q.xf(M) if sg > 0 else q.xf(M), "saddle", self.BACK)
                e = snap(self.sd, [c - (0, 0, .35)], .05)[0]
                self.put(fringe(np.stack([e + (k, 0, 0) for k in np.linspace(-.35, .35, 12)]), 1.1, "leather #b08a58", sg, self.sd), "saddle", self.BACK)

    def _pack(self, lt, me, col, tops):
        for x in (1.0, -1.1):
            z = self.back(x)[0]
            for sg in (1, -1):
                b = np.array([(x + .06 * sg, -1.0 * sg, z - .22), (x + .06 * sg, .55 * sg, z + 1.15)])
                self.put(box(np.linalg.norm(b[1] - b[0]), .16, .30, "wood #7a5a38", bevel=.03, center=False).move(0, 0, 0).aim(b[0], b[1], (1, 0, 0)), "saddle", self.BACK)
        for sg in (1, -1):
            q = plate([(-1.9, -.5), (1.7, -.5), (1.8, .3), (1.5, .5), (-1.7, .5), (-2.0, .3)], .12, "wood #7a5a38", plane="xy", bevel=.03)
            M = self.at_skin((0, 1.05 * sg, 12.2), (1, 0, 0), .06, self.sd)
            self.put(q.xf(M), "saddle", self.BACK)

    # ---------------------------------------------------------------- stirrups
    def stirrups(self, kind="iron", mat=None, leather=None, start=(.85, 1.55, 12.3), feet=None, w=.2, hang=None):
        """kind: iron, shovel (broad Turkish plate), slipper, wood, hooded, abumi, ring, box. feet: soles of the rider's feet, or hang=length of the leathers when nobody rides"""
        feet = feet or self.FEET
        for sg, ft in zip((1, -1), feet):
            a = np.array(start, float) * (1, sg, 1)
            ft = np.array(ft, float) if hang is None else a + (0, sg * .55, -hang)
            p, eye_ = stirrup(kind, mat)
            if hang is not None and kind not in ("shovel", "abumi", "slipper"):
                p = p.rot("z", 78 * sg)
            e = ft + np.array([0, 0, eye_])
            pts = path([a, a * (.75, 1, 1) + e * (.25, 0, 0) + (0, sg * .55, -.9), (a + e) / 2 + (0, sg * .22, -.2), e], 22)
            for _ in range(5):
                pts = pts + slope(self.sd, pts, .06) * np.maximum(.05 - self.sd(pts), 0)[:, None]
                pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
            N = np.tile([0, sg * 1.0, .15], (len(pts), 1))
            q = band(pts, N, w, .045, leather or self.leather, both=True)
            if hang is not None:                                # an empty iron lies flat on the horse's side
                p = p.move(0, sg * .12, 0)
            q = q + band(pts[3:] + (0, sg * .055, 0), N[3:], w, .045, leather or self.leather, both=True) + buckle(w, None, .022, "steel", leather or self.leather).xf(np.stack([unit(pts[8] - pts[6]), np.cross(N[7], unit(pts[8] - pts[6])), unit(N[7])], 1)).move(*(pts[7] + N[7] * .13))
            self.put(q, "stirrups", self.BACK)
            self.put(p.move(*ft), "stirrups", self.BACK)
        return self


# ================================================================ loads: x along the animal, y outwards from 0, z up, top at 0 (for sling)
def sack(l=2.4, h=1.5, d=1.0, mat="canvas", rope_="rope", ties=2, seed=1, lumpy=.06):
    """filled sack or bale, lashed with ropes"""
    m = fabric("#8d7a58", "canvas", dirt=.5, hemline=False) if mat == "canvas" else mat
    g = np.random.default_rng(seed)
    n, k = 33, 30
    u = np.linspace(-1, 1, n)
    f = np.clip(1 - np.abs(u) ** 7, 0, 1) ** .42 * .92 + .08
    for t in np.linspace(-.52, .52, ties) if ties else ():
        f = f * (1 - .10 * np.exp(-((u - t) / .05) ** 2))
    o = ring(k, 1.0, k=2.9)
    P = np.stack([np.repeat((u * l / 2)[:, None], k, 1), d / 2 + o[None, :, 0] * d / 2 * f[:, None], -h / 2 + o[None, :, 1] * h / 2 * f[:, None]], -1)
    c = np.array([0, d / 2, -h / 2])
    W = g.normal(size=(9, 3)) * np.linspace(1.2, 5, 9)[:, None]
    P = P + (P - c) * (lumpy * sum(np.sin(P @ w + i) for i, w in enumerate(W)) / 3)[..., None]
    p = grid(P, wrap=True, caps=True, mat=m)
    for t in np.linspace(-.52, .52, ties) if ties else ():
        i = int(round((t + 1) / 2 * (n - 1)))
        p = p + rope(np.concatenate([P[i], P[i][:3]]) + (P[i][list(range(k)) + [0, 1, 2]] - c * (0, 1, 1) - P[i].mean(0) * (1, 0, 0)) * .02, .05, 3, None, 5, rope_)
    return p


def chest(l=2.6, h=1.4, d=1.15, mat="wood #6b4a2e planks=.45", iron="iron dirt=.4", lid=.32):
    """travelling chest with iron bands"""
    p = box(l, d, h - lid, mat, bevel=.03).move(0, d / 2, -lid - (h - lid) / 2) + box(l + .06, d + .06, lid - .03, mat, bevel=.03).move(0, d / 2, -lid / 2)
    for x in (-l * .36, 0, l * .36):
        p = p + box(.16, .03, h - .02, iron, bevel=.008).move(x, d + .035, -h / 2) + box(.16, d + .08, .03, iron, bevel=.008).move(x, d / 2, .005)
        p = p + rivets([(x, d + .05, -h * q) for q in (.12, .4, .65, .92)], .035, iron, np.tile([0, 1.0, 0], (4, 1)))
    for x in (-1, 1):
        p = p + tube(path([(x * (l / 2 + .02), d * .3, -h * .42), (x * (l / 2 + .14), d * .3, -h * .5), (x * (l / 2 + .14), d * .7, -h * .5), (x * (l / 2 + .02), d * .7, -h * .42)], 12), .035, 6, iron)
    return p + box(.28, .05, .34, iron, bevel=.015).move(0, d + .06, -lid - .12)


def waterskin(l=2.0, r=.42, mat="leather #3a2818 wear=.3 rough=.35", cord="rope"):
    """goat skin full of water, legs and neck tied"""
    p = body([(-l / 2, .10, -.55, -.35), (-l / 2 + .12, r * .55, -.86, -.22), (-l * .28, r * .92, -1.06, -.16), (0, r, -1.12, -.14), (l * .28, r * .86, -1.0, -.16), (l * .40, r * .45, -.76, -.24), (l * .46, .11, -.58, -.34), (l * .54, .12, -.55, -.30)], 20, mat)
    for x, y in ((-l * .36, .24), (-l * .36, -.24), (l * .3, .26), (l * .3, -.26)):
        e = np.array([x * 1.25, y * 1.5, -.12])
        p = p + tube(path([(x, y, -.42), (x * 1.12, y * 1.3, -.26), e], 7), np.linspace(.13, .05, 7), 8, mat) + tube(ring(10, .075)[:, [0, 1, 1]] * (1, 1, 0) + e * (1, 1, 1) - (x * .03, 0, .04), .025, 5, cord, closed=True)
    return p.move(0, r + .05, .1)


def basket(r=.62, h=1.2, mat="straw #a58550 rough=.8", coils=11):
    """round pannier of coiled straw"""
    z = np.linspace(-h, 0, coils)
    out = [tube(np.c_[ring(26, r * (.80 + .22 * math.sin((q + h) / h * 1.9)))[:, 0], ring(26, r * (.80 + .22 * math.sin((q + h) / h * 1.9)))[:, 1], np.full(26, q)], h / coils * .62, 7, mat, closed=True) for q in z]
    return join(out + [cyl(r * .8, .06, 20, mat).move(0, 0, -h), cyl(r * .93, .05, 20, "straw #7d643c").move(0, 0, -.12)]).move(0, r + .1, 0)


def rolled(l=3.6, r=.42, mat="wool #7a1f1f", ties=3, cord="rope", end=None):
    """rolled carpet or tent cloth along x"""
    n, k = 25, 22
    u = np.linspace(-1, 1, n)
    q = 1 + .02 * np.sin(u * 23)
    for t in np.linspace(-.7, .7, ties):
        q = q - .08 * np.exp(-((u - t) / .05) ** 2)
    P = np.stack([u * l / 2, 0 * u, -.10 * np.abs(u) ** 3], 1)
    p = sweep(P, ring(k, r), mat, up=(0, 0, 1), scale=q)
    a = np.linspace(0, 4.6 * 2 * np.pi, 80)
    for sg in (1, -1):
        p = p + tube(np.stack([0 * a, np.cos(a) * a * r * .84 / a[-1], np.sin(a) * a * r * .84 / a[-1]], 1) + P[-1 if sg > 0 else 0], r * .09, 5, end or mat, caps=False)
    for t in np.linspace(-.7, .7, ties):
        p = p + rope(np.c_[np.full(20, t * l / 2), ring(20, r * .97)][list(range(20)) + [0, 1]] + (0, 0, -.10 * abs(t) ** 3), .045, 3, None, 5, cord)
    return p.move(0, r + .02, -r)


def pot(r=.42, h=.62, mat="copper #8a4a2a wear=.5"):
    """round kettle with a handle"""
    return (lathe([(0, 0), (r * .7, .02), (r, h * .35), (r * .96, h * .6), (r * .72, h * .9), (r * .80, h), (r * .74, h), (r * .66, h * .9), (r * .5, h * .7)], 26, mat) + tube(path([(-r * .78, 0, h * .95), (-r * .6, 0, h * 1.5), (r * .6, 0, h * 1.5), (r * .78, 0, h * .95)], 14), .03, 6, "iron")).move(0, r + .05, -h * 1.5)


def chainlinks(P, l=.1, r=.02, mat="steel"):
    """chain along a line: links of length l (the line is walked in steps of l * .8)"""
    P = np.asarray(P, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(L[-1] / (l * .8)))
    k = np.linspace(0, L[-1], n + 1)
    Q = np.stack([np.interp(k, L, P[:, i]) for i in range(3)], 1)
    a = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    link = tube(np.stack([np.cos(a) * l * .5, np.sin(a) * l * .3, 0 * a], 1), r, 5, mat, closed=True)
    return join([(link if i % 2 else link.rot("x", 90)).aim(Q[i] - (Q[i + 1] - Q[i]) * 0, Q[i + 1]).move(*((Q[i + 1] - Q[i]) * .5)) for i in range(n)])


def stirrup(kind="iron", mat=None):
    """stirrup, tread in the origin, foot along +X; -> part, height of the eye for the strap"""
    if kind in ("iron", "ring", "brass"):
        m = mat or ("brass" if kind == "brass" else "steel wear=.5")
        a = np.linspace(-.12 * np.pi, 1.12 * np.pi, 25)
        q = np.stack([0 * a, np.cos(a) * .46, .5 + np.sin(a) * .5 + .14 * np.exp(-((a - np.pi / 2) / .35) ** 2)], 1)
        q = np.concatenate([[(0, .46, .10)], q[1:-1], [(0, -.46, .10)]])
        k = np.interp(np.linspace(0, 1, len(q)), [0, .5, 1], [1, 0, 1])
        p = sweep(q, ring(8), m, up=(1, 0, 0), scale=np.stack([.04 + .015 * k, .042 + .06 * k], 1))
        o = ring(18, .46, k=3.2)
        tr = plate(np.c_[o[:, 0] * .52, o[:, 1] * 1.08], .06, m, holes=[np.c_[o[:, 0] * .3 , o[:, 1] * .34 + sg * .27] for sg in (-1, 1)], bevel=.012, plane="xy")
        eye_ = wire_ring(.15, .035, m, oval=1.0, seg=14).rot("z", 90).move(0, 0, 1.24)
        return p + tr + eye_, 1.32
    if kind in ("shovel", "slipper"):
        m = mat or "oldbronze"
        n = 15
        x = np.linspace(-.78, .78, n)
        w = .40 + .16 * np.abs(x / .78) ** 2
        h = 1.05 * np.exp(-(x / .42) ** 2) + .10
        rows = []
        for t in np.linspace(-1, 1, 15):
            y = np.sign(t) * np.minimum(1, abs(t) / .55) * w
            z = np.where(abs(t) > .55, (abs(t) - .55) / .45 * h, 0)
            rows.append(np.stack([x, y * (1 - .28 * z), z], 1))
        p = sheet(np.array(rows)[::-1], .035, m, 0)
        bar = tube(np.stack([0 * w[:9], np.linspace(-.32, .32, 9), 1.12 + .16 * np.cos(np.linspace(-1, 1, 9) * np.pi / 2)], 1), .05, 7, m)
        return p + bar + wire_ring(.13, .035, m, seg=12).rot("z", 90).move(0, 0, 1.38), 1.46
    if kind in ("wood", "hooded", "box"):
        m = mat or "oak"
        a = np.linspace(.06 * np.pi, .94 * np.pi, 15)
        q = np.concatenate([[(0, .5, .02)], np.stack([0 * a, np.cos(a) * .5, .42 + np.sin(a) * .62], 1), [(0, -.5, .02)]])
        p = sweep(q, np.array([(-.035, -.24), (.035, -.24), (.035, .24), (-.035, .24)]), m, up=(1, 0, 0), smooth=False).bevel(.012, 1)
        p = p + box(.5, 1.0, .1, m, bevel=.03).move(0, 0, 0) + cyl(.045, 1.1, 8, "iron", "y").move(0, -.55, .06) + cyl(.05, .5, 8, m, "y").move(0, -.25, 1.0)
        if kind == "hooded":
            u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 15), indexing="ij")
            y = np.sin(v * np.pi / 2) * .56 * (1 - .25 * u ** 2)
            z = .04 + (np.cos(v * np.pi / 2) ** .6) * (1.06 - .55 * u ** 1.6)
            c = np.stack([.16 + u * .62 - .1 * np.abs(v) * u, y, z], -1)
            p = p + sheet(c[::-1], .04, hide("#3a2416", "#b99a66"), 0) + boss(.13, .05, "brass").rot("y", 60).move(.62, 0, .72)
        return p, 1.12
    if kind == "abumi":                                         # Japanese: an open shoe
        m = mat or "lacquer #1c1512"
        n = 17
        u = np.linspace(0, 1, n)
        X = np.interp(u, [0, .6, .8, 1], [-.95, .55, .72, .42])
        Z = np.interp(u, [0, .6, .72, .85, 1], [.10, .0, .10, .5, 1.05])
        X, Z = path(np.c_[X, 0 * X, Z], n)[:, [0, 2]].T
        w = np.interp(u, [0, .5, .8, 1], [.36, .46, .40, .16])
        v = np.linspace(-1, 1, 9)
        P = np.stack([np.repeat(X[:, None], 9, 1), w[:, None] * v, Z[:, None] + .22 * (np.abs(v) ** 3) * np.interp(u, [0, .6, 1], [.6, 1, .1])[:, None]], -1)
        return sheet(P[::-1], .05, m, 0) + box(.12, .3, .3, "iron", bevel=.02).move(.42, 0, 1.12) + wire_ring(.12, .03, "iron", seg=12).rot("z", 90).move(.42, 0, 1.33), 1.42
    raise ValueError("unknown stirrup '%s'" % kind)


HOOF_AT = dict(FL=(4.38, .845), FR=(4.38, -.845), BL=(-4.78, .93), BR=(-4.78, -.93))


def horse(name="Horse", breed="warmblood", coat="bay", face="star", legs="", patches="", mane=None, tail=None, side=-1, hooves="#3a322c", shod=True, size=None, seed=1, detail=1.0, eye="#2a1509", ribbon="silk #8a1c1c", **shape):
    """a horse on the game's skeleton, ready to be dressed.
    breed: BREEDS; coat: COATS or a dict(like="bay", base="#...", ...); face, legs, patches: see paint_coat; mane, tail: see make_mane, make_tail (None: as the breed);
    side: the mane falls right (-1) or left (1); size: 1 = 170 cm at the withers; shape: any factor of PLAIN"""
    o = {**PLAIN, **BREEDS[breed], **shape}
    size = size or o["size"]
    form = {k: v for k, v in o.items() if k not in ("size", "mane", "tail", "feather", "hoof", "ears", "shag")}
    s, p = body_part(form, .225 / detail)
    c = dict(COATS[coat]) if isinstance(coat, str) else dict(COATS[coat.get("like", "bay")], **coat)
    if "leopard" in patches or "blanket" in patches:
        c["spots"] = 1
    if o["shag"]:
        c.update(rough=.5 + .22 * o["shag"], coarse=.4 + .6 * o["shag"])
    k = o["head"]
    paint_coat(p, face, legs, patches, seed, k)
    m = Horse(name, RIG, TURN, s, p, size)
    m.o, m.colours = o, c
    key = repr(sorted(c.items()))
    m.paint("coat", lambda n: coat_mat(n, c), key)
    m.paint("mane", lambda n: hair_mat(n, *c["mane"]), key)
    m.paint("fetlock", (lambda n: hair_mat(n, "#b9b0a0", "#e6dfd2")) if "all" in legs else (lambda n: hair_mat(n, c["points"], c["mane"][1])), key + str("all" in legs))
    m.paint("hoof", lambda n: hoof_mat(n, hooves), hooves)
    m.paint("eye", lambda n: eye_mat(n, eye), eye)
    m.paint("bareskin", "plain %s rough=.6 bumpy=.2" % c.get("skin", "#2a2220"))
    m.put(p, "coat")
    # ---- ears
    e = ear(17.5 * o["ears"], 7.6 * (1 + (o["ears"] - 1) * .35))
    B = rot("z", 20) @ rot("x", -13) @ rot("y", 14)
    q = e.xf(B * CM * k).move(*headspace((2.4, 4.2, -1.6), k))
    r = np.random.default_rng(seed)
    n = 44
    u = np.stack([r.uniform(-1.2, .6, n), r.uniform(-2.3, 2.3, n), r.uniform(1.5, 8, n)], 1)
    P = u[:, None] + unit(np.c_[np.full(n, .9), -u[:, 1] * .35, np.full(n, 2.2)] + r.normal(size=(n, 3)) * .3)[:, None] * (np.linspace(0, 1, 4)[None, :, None] * r.uniform(2.5, 4.5, n)[:, None, None])
    fluff = locks(P, r.uniform(.18, .4, n), .4, "coat", up=(1.0, 0, 0)).xf(B * CM * k).move(*headspace((2.4, 4.2, -1.6), k))
    for sg in (1, -1):
        g = q.copy() if sg > 0 else q.scale((1, -1, 1))
        inn = g.at.pop("inner")
        g.at["shade"] = -.3 + .9 * inn
        g.at["points"] = .15 * (1 - inn)
        g.at["white"] = np.full(len(g.v), -1.0)
        m.put(g, "coat", "skin_head")
        g = fluff.copy() if sg > 0 else fluff.scale((1, -1, 1))
        g.at.update(shade=np.ones(len(g.v)), white=np.full(len(g.v), -1.0))
        m.put(g, "coat", "skin_head")
    # ---- eyes with lashes
    U = -EU if np.cross(EF, EU) @ EN < 0 else EU
    E = np.stack([EF, U, EN], 1)
    b = eyeball(2.62).xf(HEAD_B @ E * CM * k).move(*headspace(EYE - EN * .1, k))
    n = 26
    f = np.linspace(-.8, .7, n)
    a = EYE + np.outer(f * 2.75, EF) + np.outer(1.62 * (1 - f * f) ** .62 + .1, EU) + EN * 2.05
    d = unit(EN * 1.0 + EU * .1 + np.outer(f * .5, EF) - HEAD_B.T @ np.array([0, 0, .7]) + r.normal(size=(n, 3)) * .12)
    P = a[:, None] + d[:, None] * (np.array([0, .5, 1.0, 1.5])[None, :, None] * r.uniform(.8, 1.15, n)[:, None, None]) + EU * (np.array([0, -.1, -.05, .15])[None, :, None])
    P = np.array([headspace(v, k) for v in P])
    for g, ty in ((b, "eyes"), (locks(P, .02, .8, "mane"), "hair")):
        m.put(g, ty, "skin_head")
        m.put(g.scale((1, -1, 1)), ty, "skin_head")
    # ---- hooves
    for i, (x, y) in HOOF_AT.items():
        z = o["hoof"] * (1 + (o["bone"] - 1) * .3)
        g = hoof(i[0] == "F", shod).scale((z, z, 1))
        m.put((g if y > 0 else g.scale((1, -1, 1))).move(x, y, 0), "hooves", "skin_toe_" + i)
    # ---- hair
    m.put(feathers(m, max(.12, o["feather"])), "hair")
    for g in (make_mane(m, mane or o["mane"], side, seed=seed + 3, ribbon=ribbon), make_tail(m, tail or o["tail"], seed=seed + 5, ribbon=ribbon)):
        if g is not None:
            m.put(g, "hair")
    m.show = dict(ground="grass", anim="UnitHorse_IdleC")
    return m
