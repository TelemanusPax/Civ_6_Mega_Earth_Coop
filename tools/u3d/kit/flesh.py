"""Bare bodies: real anatomy, skin, paint, tattoos, scars and hair for the parts of a man that no clothes cover. See GUIDE_flesh.md.
flesh.undress(s, hair=.4, sweat=.4, paint="hail", tattoo="puhoro")   a Soldier (or f, o): call it once, any time before s.done()
p = flesh.refine(body, "#7a4a30", muscle=.7, fat=.1, age=.3)         the skin alone, as a Part with weights"""
import hashlib, math, os
import numpy as np
from .core import Part, CM, path, rot, join, spline_table
from . import mat
from .figure import OUT
from .skin import Body, cached, neighbours, spread, step

VERSION = 1
CHARTS = ("trunk", "arm", "leg")
Z0, X0, RT = 9.6, .2, 1.1                                       # the trunk is seen from this axis; above Z0 from the point (X0, 0, Z0)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def left(P):
    """mirrored to the left side"""
    return np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1)


_table = np.random.default_rng(11).random((32, 32, 32)).astype(np.float32)


def noise(P, size=1.0, seed=0, octaves=2):
    """soft random numbers about 0 (-1 .. 1) in space; size of the blots in units"""
    out, amp, tot = 0, 1.0, 0
    for o in range(octaves):
        q = np.asarray(P, np.float32) * (2 ** o / size) + np.float32((seed * 7.31 + o * 3.7) % 29)
        i = np.floor(q).astype(np.int32)
        f = q - i
        f = f * f * (3 - 2 * f)
        s = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    s = s + _table[(i[:, 0] + a) & 31, (i[:, 1] + b) & 31, (i[:, 2] + c) & 31] * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
        out, tot, amp = out + amp * (s * 2 - 1) * 1.6, tot + amp, amp * .55
    return out / tot


# ---------------------------------------------------------------- pictures from triangles
def raster(Q, A, shape, depth=None):
    """triangles Q (T, 3, 2) in pixels (x, y) carrying values A (T, 3, k) -> picture (h, w, k), mask. depth (T, 3): the greatest wins"""
    h, w = shape
    lo, hi = np.maximum(np.ceil(Q.min(1) - .5), 0).astype(int), np.minimum(np.floor(Q.max(1) - .5), (w - 1, h - 1)).astype(int)
    n = np.maximum(hi - lo + 1, 0)
    c = n[:, 0] * n[:, 1]
    T = np.repeat(np.arange(len(Q)), c)
    k = np.arange(len(T)) - np.repeat(np.cumsum(c) - c, c)
    x, y = lo[T, 0] + k % np.maximum(n[T, 0], 1), lo[T, 1] + k // np.maximum(n[T, 0], 1)
    a, b, d = (Q[T, i] for i in range(3))
    px, py = x + .5, y + .5
    ar = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    ar = np.where(np.abs(ar) < 1e-12, 1e-12, ar)
    u = ((px - a[:, 0]) * (d[:, 1] - a[:, 1]) - (py - a[:, 1]) * (d[:, 0] - a[:, 0])) / ar
    v = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / ar
    m = (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1.001)
    T, x, y, B = T[m], x[m], y[m], np.stack([1 - u - v, u, v], 1)[m]
    if depth is not None:
        o = np.argsort((depth[T] * B).sum(1), kind="stable")
        T, x, y, B = T[o], x[o], y[o], B[o]
    out, mask = np.zeros((h, w, A.shape[2])), np.zeros((h, w), bool)
    out[y, x], mask[y, x] = (A[T] * B[:, :, None]).sum(1), True
    return out, mask


class Sheet:
    """values on a grid of two coordinates, made from triangles; called with coordinates it gives the values between the grid points"""

    def __init__(self, Q, A, lo, hi, h, depth=None, grow=12):
        self.lo, self.h = np.array(lo, float), np.array(h, float)
        n = np.ceil((np.array(hi, float) - lo) / self.h).astype(int)
        G, m = raster((Q - self.lo) / self.h, A, (n[1], n[0]), depth)
        self.mask = m.copy()
        for _ in range(grow):                                   # runs on a little beyond its border
            W, S = np.zeros(m.shape), np.zeros(G.shape)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                r = np.roll(m, (dy, dx), (0, 1))
                W += r
                S += np.roll(G, (dy, dx), (0, 1)) * r[..., None]
            new = ~m & (W > 0)
            G[new] = S[new] / W[new][:, None]
            m = m | new
        self.G = G.astype(np.float32)

    def __call__(self, u, v, G=None):
        G = self.G if G is None else G
        q = (np.stack([np.asarray(u, float), np.asarray(v, float)], -1) - self.lo) / self.h - .5
        q = np.clip(q, 0, (G.shape[1] - 1.001, G.shape[0] - 1.001))
        i = q.astype(int)
        f = (q - i).astype(np.float32)
        x, y, a, b = i[..., 0], i[..., 1], f[..., :1], f[..., 1:]
        return (G[y, x] * (1 - a) + G[y, x + 1] * a) * (1 - b) + (G[y + 1, x] * (1 - a) + G[y + 1, x + 1] * a) * b


# ---------------------------------------------------------------- where things are on a body
class Map:
    """coordinates on the skin of a body in the rest pose. Angles in degrees: 0 front, 90 outside, 180 back, -90 inside; the way along: heights on the trunk, shares on a limb (0 shoulder or hip, .5 elbow or knee, 1 wrist or ankle)"""

    def __init__(self, b):
        self.b, J = b, b.J
        Y = lambda n: np.array([J[n][0], abs(J[n][1]), J[n][2]], float)
        self.ax = dict(arm=(Y("LArm"), Y("LForearm"), Y("LHand")), leg=(Y("LLeg"), Y("LShin"), Y("LFoot")))
        self.len = {k: np.linalg.norm(B - A) + np.linalg.norm(C - B) for k, (A, B, C) in self.ax.items()}
        p = b.part
        self.arms = sum(x for k, x in p.w.items() if k[1:] in ("Arm", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand"))
        self.legs = sum(x for k, x in p.w.items() if k[1:] in ("Leg", "Shin", "Foot", "Toe1"))
        T = p.lv[p.tris()[0]]
        N = p.normals()
        T = T[(p.v[T][:, :, 1] > -.08).all(1)]                  # the left half
        V = np.concatenate([p.v, N], 1)[T]
        F = V.reshape(-1, 6)
        V7 = lambda V, r: np.concatenate([V, r[..., None]], -1)
        self.sheet = {}
        for c, w, lo, hi, h in (("trunk", 1 - self.arms - self.legs, (-200, 5.4), (200, 11.7), (3, .04)), ("arm", self.arms, (-200, -.7), (200, 5.4), (4, .04)), ("leg", self.legs, (-200, -1.0), (200, 6.2), (3, .04))):
            m = (w[T] > .06).any(1)
            a, s, r = self.coords(F[:, :3], c)[:3]
            a, s, r = a.reshape(-1, 3)[m], s.reshape(-1, 3)[m], r.reshape(-1, 3)[m]
            a = a + 360 * np.round((a[:, :1] - a) / 360)
            Q, A, D = np.stack([a, s], -1), V7(V[m], r), -r
            if c == "trunk":                                    # its right half is the mirror image
                q, A2 = Q * (-1, 1), A * (1, -1, 1, 1, -1, 1, 1)
                Q, A, D = np.concatenate([Q, q]), np.concatenate([A, A2]), np.concatenate([D, D])
            Q, A, D = np.concatenate([Q, Q + (360, 0), Q - (360, 0)]), np.concatenate([A] * 3), np.concatenate([D] * 3)
            self.sheet[c] = Sheet(Q, A, lo, hi, h, D)
        body = (self.arms[T] < .8).all(1)
        for c, s in (("front", 1), ("back", -1)):
            m = body & (V[:, :, 3] * s > .02).all(1)
            Q, A, D = V[m][:, :, 1:3], V[m], V[m][:, :, 0] * s
            Q, A, D = np.concatenate([Q, Q * (-1, 1)]), np.concatenate([A, A * (1, -1, 1, 1, -1, 1)]), np.concatenate([D, D])
            self.sheet[c] = Sheet(Q, A, (-2.2, 5.4), (2.2, 11.7), (.05, .05), D)

    def coords(self, Q, c):
        """points (left side for limbs) -> angle, way along in units, distance from the middle, direction outwards"""
        if c == "trunk":
            x, y, z = Q[:, 0] - X0, Q[:, 1], Q[:, 2]
            r = np.hypot(x, y)
            return np.degrees(np.arctan2(y, x)), np.where(z > Z0, Z0 + RT * np.arctan2(z - Z0, r), z), np.where(z > Z0, np.hypot(r, z - Z0), r), None
        A, B, C = self.ax[c]
        l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
        d1, d2 = (B - A) / l1, (C - B) / l2
        a, b = (Q - A) @ d1, (Q - B) @ d2
        w = step((Q - B) @ unit(d1 + d2), -.5, .5)
        s = a * (1 - w) + (l1 + b) * w
        o = (A + a[:, None] * d1) * (1 - w)[:, None] + (B + b[:, None] * d2) * w[:, None]
        T = unit(d1 * (1 - w)[:, None] + d2 * w[:, None])
        f = unit(np.array([1.0, 0, 0]) - T[:, :1] * T)
        e = Q - o
        x, y = (e * f).sum(1), (e * np.cross(f, T)).sum(1)
        return np.degrees(np.arctan2(y, x)), s, np.hypot(x, y), unit(e)

    def at(self, c, a, s, n=False):
        """places on the skin: c = trunk (a = angle, s = height), front or back (a = y, s = z), arm or leg (a = angle, s = share); with normals when n"""
        r = self.sheet[c](a, np.asarray(s, float) * self.len.get(c, 1.0))
        return (r[..., :3], unit(r[..., 3:6])) if n else r[..., :3]

    def line(self, c, pts, n=None):
        """a smooth line on the skin through (a, s) places"""
        P = path(pts, max(12, (n or len(pts) * 6)))
        return self.at(c, P[:, 0], P[:, 1]).astype(float)


def near(P, L):
    """nearest place on a line of points: distance, share of the way (0-1), vector from the line, direction of the line"""
    a, ab = L[:-1], np.diff(L, axis=0)
    l2 = np.maximum((ab ** 2).sum(1), 1e-12)
    e = P[:, None] - a[None]
    t = np.clip((e * ab).sum(-1) / l2, 0, 1)
    d = e - t[..., None] * ab
    q = (d ** 2).sum(-1)
    i = np.argmin(q, 1)
    k = np.arange(len(P))
    s = np.concatenate([[0], np.cumsum(l2 ** .5)])
    return q[k, i] ** .5, (s[i] + t[k, i] * l2[i] ** .5) / s[-1], d[k, i], (ab / l2[:, None] ** .5)[i]


# ---------------------------------------------------------------- the muscles of arm and leg: rows of (share of the way, angle, half width in degrees, height in cm)
ARM = [
    [(-.12, 22, 20, 0), (-.03, 26, 28, .35), (.08, 38, 27, .55), (.18, 62, 17, .36), (.27, 84, 8, 0)],                  # deltoid: front, middle, back
    [(-.14, 88, 26, 0), (-.04, 88, 30, .35), (.08, 88, 26, .55), (.18, 88, 17, .42), (.28, 88, 8, 0)],
    [(-.12, 156, 24, 0), (-.03, 150, 30, .3), (.08, 137, 27, .5), (.18, 113, 17, .32), (.27, 94, 8, 0)],
    [(.10, -8, 28, 0), (.17, -6, 38, .3), (.28, -4, 46, .62), (.37, -3, 41, .50), (.44, -4, 22, .24), (.49, -8, 9, .06)],            # biceps
    [(.23, 64, 10, 0), (.33, 63, 18, .30), (.41, 58, 18, .26), (.47, 50, 12, 0)],                                              # brachialis
    [(.05, 144, 16, 0), (.15, 135, 28, .38), (.25, 128, 29, .52), (.34, 131, 19, .24), (.43, 142, 10, 0)],                     # triceps: outer head, long head, tendon
    [(.02, -152, 20, 0), (.12, -142, 32, .4), (.24, -136, 34, .5), (.34, -140, 24, .3), (.44, -152, 10, 0)],
    [(.30, 178, 26, 0), (.40, 178, 24, .14), (.47, 180, 14, .06), (.49, 180, 12, 0)],
    [(.39, 72, 9, 0), (.46, 54, 19, .40), (.53, 40, 26, .58), (.61, 28, 24, .46), (.71, 16, 16, .20), (.82, 6, 10, 0)],              # forearm: brachioradialis, extensors, flexors
    [(.49, 102, 12, 0), (.55, 94, 27, .40), (.63, 97, 28, .42), (.73, 101, 20, .20), (.85, 100, 12, 0)],
    [(.51, 152, 9, 0), (.61, 143, 15, .22), (.75, 141, 11, .10), (.86, 140, 8, 0)],
    [(.47, -88, 10, 0), (.53, -64, 32, .44), (.62, -59, 36, .46), (.73, -62, 26, .22), (.85, -66, 16, 0)],
    [(.49, -124, 12, 0), (.59, -119, 24, .36), (.71, -120, 18, .17), (.85, -126, 10, 0)],
]
LEG = [
    [(-.05, 18, 12, 0), (.08, 9, 21, .28), (.21, 3, 27, .44), (.33, 1, 22, .32), (.42, 0, 13, .06), (.46, 0, 9, 0)],                 # thigh: rectus, vastus outer and inner
    [(.02, 62, 16, 0), (.14, 57, 26, .30), (.26, 49, 28, .46), (.37, 41, 22, .44), (.445, 34, 12, .12), (.47, 32, 8, 0)],
    [(.20, -40, 9, 0), (.31, -41, 20, .30), (.405, -43, 26, .60), (.455, -45, 18, .32), (.49, -45, 9, 0)],
    [(-.04, 44, 9, .12), (.06, 2, 8, .14), (.16, -37, 9, .22), (.28, -67, 10, .26), (.40, -86, 11, .26), (.50, -89, 9, .16), (.57, -68, 7, 0)],         # sartorius
    [(-.08, -72, 28, .1), (.08, -82, 34, .34), (.20, -90, 26, .26), (.33, -92, 14, 0)],                                       # adductors
    [(.08, -122, 16, 0), (.27, -124, 21, .30), (.41, -117, 13, .25), (.51, -108, 7, .14), (.56, -98, 7, 0)],
    [(.02, -156, 16, 0), (.19, -155, 23, .42), (.33, -152, 17, .36), (.43, -145, 8, .30), (.51, -135, 6, .16), (.56, -124, 6, 0)],                  # hamstrings
    [(.02, 156, 18, 0), (.19, 150, 25, .44), (.33, 146, 18, .38), (.43, 138, 9, .32), (.51, 127, 7, .20), (.56, 118, 6, 0)],
    [(.02, 98, 14, 0), (.22, 99, 20, .20), (.38, 90, 13, .16), (.49, 74, 8, .08), (.53, 64, 7, 0)],                             # tendon sheet on the outside
    [(.53, 22, 9, 0), (.60, 24, 17, .32), (.70, 22, 17, .35), (.80, 15, 12, .18), (.92, 3, 8, 0)],                               # shank: tibialis, peroneus, calf, soleus
    [(.53, 78, 11, 0), (.62, 78, 17, .25), (.74, 85, 14, .20), (.88, 102, 9, 0)],
    [(.46, -164, 12, 0), (.55, -149, 27, .40), (.63, -141, 35, .64), (.695, -142, 30, .46), (.735, -148, 20, .10), (.76, -152, 14, 0)],
    [(.46, 164, 12, 0), (.55, 152, 26, .36), (.62, 146, 31, .54), (.675, 148, 26, .34), (.71, 152, 16, .06), (.735, 154, 12, 0)],
    [(.61, -103, 11, 0), (.71, -111, 18, .26), (.80, -122, 14, .16), (.90, -138, 8, 0)],
    [(.59, 113, 11, 0), (.69, 114, 17, .23), (.79, 124, 12, .13), (.90, 138, 8, 0)],
    [(.70, 180, 20, 0), (.79, 180, 14, .22), (.88, 180, 9, .32), (1.0, 180, 8, .32)],
]


def bellies(rows, t, a, r):
    """height in cm of a group of muscles at share t, angle a, on a limb of radius r (units)"""
    out = np.zeros(len(t))
    for R in rows:
        S = spline_table(R, 48)
        m = np.nonzero((t > S[0, 0]) & (t < S[-1, 0]))[0]
        if not len(m):
            continue
        c, w, h = (np.interp(t[m], S[:, 0], S[:, k]) for k in (1, 2, 3))
        x = np.abs((a[m] - c + 180) % 360 - 180) / np.maximum(w, 1)
        out[m] += (h * (.58 * np.maximum(1 - x ** 2.4, 0) ** .8 + .42 * np.exp(-(x * .95) ** 2))) ** 6
    return out ** (1 / 6)


class Relief:
    """height of the living surface over the smooth body in cm, for any point of the smooth skin"""

    def __init__(self, m, muscle=.6, fat=.25, age=.3, female=0.0, seed=0):
        self.m, self.seed, self.items = m, seed, []
        self.sharp = M = muscle * (1 - .75 * min(1, fat)) * (1 - .55 * female)
        old = max(0.0, age - .45) / .55
        self.lean = L = float(np.clip(1.05 - 1.7 * fat - .25 * max(0, muscle - .5) + .25 * old * (fat < .5), 0, 1.1)) * (1 - .55 * female)
        self.fat, self.old, self.female = fat, old, female
        man = 1 - female
        A = self
        f, b, t, arm, leg = "front", "back", "trunk", "arm", "leg"
        # ---- neck and collar bones
        A.pad(f, (0, 10.60), (1.3, 1.5), -.26 - .26 * L)
        A.ridge(f, [(.10, 10.66), (.17, 10.84), (.27, 11.05), (.36, 11.2)], .8, .22 * L, ends=.35)
        A.ridge(f, [(.13, 10.67), (.38, 10.72), (.72, 10.76), (1.08, 10.81), (1.40, 10.88)], .95, .06 + .36 * L, ends=.2)
        A.pad(f, (.66, 10.97), (3.4, 1.4), -.50 * L, 75)
        A.pad(f, (.96, 10.54), (3.2, 1.6), -.30 * L - .1 * M, 80)
        # ---- chest
        if man > .5:
            A.ridge(f, [(0, 10.45), (0, 9.9), (0, 9.25)], 1.3, -.08 - .22 * M, ends=.3)
            A.pad(f, (.60, 9.86), (4.4, 5.6), .52 * M)
            A.ledge(f, [(.10, 9.34), (.32, 9.22), (.62, 9.19), (.88, 9.27), (1.05, 9.44), (1.16, 9.68)], 2.0, .05 + .24 * M + .26 * fat + .15 * old, ends=.3)
            A.ridge(f, [(1.00, 10.58), (1.17, 10.36), (1.29, 10.10), (1.36, 9.88)], 1.3, -.05 - .26 * M, ends=.25)
            A.pad(f, (.66, 9.51), (1.15, 1.25), .08)
            A.pad(f, (.66, 9.51), (.33, .33), .30)
        # ---- ribs, serratus, the arch of the ribs
        for k in range(7):
            z = 9.36 - .185 * k
            A.ridge(t, [(128, z + .27), (105, z + .10), (82, z - .05), (60, z - .20), (47, z - .27)], .75, (.24 + .05 * math.sin(k * 2.4 + self.seed)) * max(0, L - .42), ends=.4)
        for a, z, w in ((63, 9.22, .8), (65, 9.01, 1.0), (68, 8.80, 1.0), (72, 8.59, .7)):
            A.pad(t, (a, z), (.95, 2.6), .28 * M * w, -62)
        A.ledge(f, [(.06, 8.98), (.20, 8.84), (.38, 8.64), (.58, 8.44), (.78, 8.28), (.94, 8.20)], 2.5, .05 + .24 * L, ends=.3)
        A.pad(f, (0, 8.88), (1.6, 1.7), -.22 * L - .05)
        # ---- belly
        A.ridge(f, [(0, 8.75), (0, 8.3), (0, 7.88)], .95, -.04 - .22 * M, ends=.25)
        for i, z in enumerate((8.73, 8.30, 7.87)):
            A.ridge(f, [(.07, z), (.24, z + .025), (.42, z - .035)], .8, -(.44, .38, .26)[i] * M * M, ends=.3)
        A.ridge(f, [(.44, 8.62), (.53, 8.2), (.52, 7.8), (.45, 7.4), (.32, 7.05), (.19, 6.8)], 1.7, -.04 - .26 * M, ends=.3)
        A.ledge(f, [(.90, 7.44), (.72, 7.22), (.52, 7.00), (.31, 6.82), (.15, 6.70)], 1.9, .05 + .24 * M + .1 * fat, ends=.35)
        A.ledge(t, [(38, 7.36), (60, 7.60), (85, 7.78), (110, 7.80), (132, 7.68)], 2.3, .04 + .18 * M + .34 * fat, ends=.35)
        A.pad(t, (37, 7.31), (1.6, 1.6), .34 * L)
        A.pad(f, (0, 7.76), (1.0 + .25 * fat, .70 + .45 * fat), -.72 - .28 * fat)
        A.pad(f, (0, 7.85), (.38, .95), .14)
        # ---- back
        A.pad(b, (0, 10.93), (1.3, 1.3), .30 * L)
        A.ridge(b, [(0, 10.6), (0, 10.0), (0, 9.3), (0, 8.5), (0, 7.8), (0, 7.35)], 1.4, -.08 - .28 * M, ends=.2)
        for i, z in enumerate(np.arange(7.62, 10.7, .215)):
            A.pad(b, (0, z), (.7, .6), (.12 + .04 * math.sin(i * 1.7)) * L)
        A.ridge(b, [(.27, 7.32), (.31, 7.8), (.34, 8.3), (.32, 8.9), (.27, 9.4)], 2.3, .36 * M, ends=.3)
        A.ridge(b, [(.45, 10.25), (.49, 10.0), (.55, 9.7), (.64, 9.45), (.76, 9.30)], 1.6, .06 * M + .17 * L, ends=.25)
        A.ridge(b, [(.30, 10.2), (.33, 9.9), (.38, 9.6), (.48, 9.28)], 1.8, -.08 - .10 * L, ends=.3)
        A.ridge(b, [(.50, 10.24), (.80, 10.39), (1.10, 10.55), (1.38, 10.71)], 1.3, .32 * L - .30 * M, ends=.2)
        A.pad(b, (.92, 9.95), (2.6, 3.4), .32 * M, -35)
        A.ridge(b, [(.80, 9.42), (1.02, 9.55), (1.27, 9.80)], 1.8, .30 * M, ends=.25)
        A.ledge(b, [(.05, 8.55), (.20, 9.2), (.38, 9.85), (.48, 10.15)], 1.7, -.13 * M, ends=.3)
        A.ridge(t, [(120, 9.72), (113, 9.35), (109, 8.95), (112, 8.45), (121, 7.95)], 2.6, .36 * M, ends=.25)
        A.pad(b, (.30, 7.30), (1.1, 1.0), -.28 * (1 - .4 * fat))
        # ---- seat
        A.ridge(b, [(0, 7.15), (0, 6.8), (0, 6.35)], .8, -.5, ends=.2)
        A.ledge(b, [(.98, 6.26), (.72, 6.08), (.43, 6.03), (.12, 6.12)], 1.5, .30 + .15 * fat, ends=.35)
        A.pad(t, (100, 6.78), (4.6, 3.6), -.40 * M)
        # ---- elbow, knee, shin, heel
        A.pad(arm, (182, .487), (1.1, 1.2), .30 + .12 * L)
        A.pad(arm, (-97, .478), (1.0, 1.1), .20 + .18 * L)
        A.pad(arm, (4, .497), (1.6, 1.8), -.20)
        A.ridge(arm, [(182, .50), (174, .60), (166, .72), (160, .84)], .6, .04 + .10 * L, ends=.25)
        A.pad(leg, (1, .494), (2.5, 2.3), .20 + .24 * L)
        for s in (1, -1):
            A.pad(leg, (s * 44, .497), (2.3, 1.2), -.22 - .14 * L)
            A.pad(leg, (s * 28, .528), (1.1, 1.0), .08 + .12 * fat)
        A.ridge(leg, [(1, .52), (-1, .545), (-2, .565)], 1.0, .12 + .1 * L, ends=.3)
        A.pad(leg, (-3, .574), (1.4, 1.2), .18 + .15 * L)
        A.ridge(leg, [(-4, .575), (-12, .66), (-16, .76), (-18, .86), (-18, .95)], .7, .10 + .18 * L)
        A.pad(leg, (-46, .70), (9.5, 1.7), -.10 - .08 * L)
        for a in (142, 218):
            A.ridge(leg, [(a, .80), (a, .88), (a, .97)], 1.2, -.20 - .14 * L, ends=.35)
        A.ridge(leg, [(150, .503), (180, .506), (210, .503)], .6, -.12, ends=.35)
        if old and fat < .6:                                    # looser skin
            A.ledge(f, [(.30, 9.02), (.62, 8.98), (.9, 9.06)], 1.6, .16 * old, ends=.35)
            A.ledge(f, [(-.35, 8.06), (0, 8.03), (.35, 8.06)], 1.0, .16 * old, ends=.35)
            A.ridge(arm, [(-100, .14), (-104, .26), (-102, .38)], 2.0, .34 * old, ends=.35)
            A.ledge(leg, [(-38, .462), (0, .452), (38, .462)], 1.2, .24 * old, ends=.3)

    # ---- shapes; places (a, s) as in Map.at, sizes and heights in cm
    def pad(self, c, at, size, h, turn=0.0):
        """a round rise (or hollow): size = half height and half width, turn in degrees to the left as seen from outside"""
        if abs(h) < .004:
            return
        p, n = self.m.at(c, np.array([at[0]]), np.array([at[1]]), True)
        p, n = p[0].astype(float), n[0].astype(float)
        up = (0, 0, 1) if abs(n[2]) < .9 else (0, 1, 0)
        if c in ("arm", "leg"):
            A, B, C = self.m.ax[c]
            up = -(B - A if at[1] < .5 else C - B)
        x = unit(np.cross(up, n))
        y = np.cross(n, x)
        q = math.radians(turn)
        x, y = x * math.cos(q) + y * math.sin(q), y * math.cos(q) - x * math.sin(q)
        self.items.append(("pad", p, np.stack([y / (size[0] * CM), x / (size[1] * CM), n / (max(size) * 1.6 * CM)], 1), max(size) * 2.3 * CM, h))

    def ridge(self, c, pts, w, h, ends=.12, kind="ridge"):
        """a rounded ridge (h < 0: furrow) of half width w along a line, running out at the ends (share)"""
        if abs(h) > .004:
            L = self.m.line(c, pts)
            self.items.append((kind, L, w * CM, ends, h))

    def ledge(self, c, pts, w, h, ends=.12):
        """a fold: higher to the left of the line as seen from outside, lower to the right"""
        self.ridge(c, pts, w, h, ends, "ledge")

    def shapes(self, Q, N):
        d = np.zeros(len(Q))
        for it in self.items:
            if it[0] == "pad":
                _, p, M, R, h = it
                m = np.nonzero((np.abs(Q - p) < R).all(1))[0]
                if len(m):
                    q = (((Q[m] - p) @ M) ** 2).sum(1)
                    d[m] += h * np.exp(-q * 1.1)
            else:
                k, L, w, ends, h = it
                m = np.nonzero(((Q > L.min(0) - 2.8 * w) & (Q < L.max(0) + 2.8 * w)).all(1))[0]
                if len(m):
                    r, t, e, T = near(Q[m], L)
                    x = r / w
                    run = step(t, 0, ends) * step(t, 1, 1 - ends) if ends else 1
                    if k == "ledge":
                        u = (e * np.cross(N[m], T)).sum(1) / w
                        x = 2.0 * u * np.exp(-u * u) * np.exp(-(np.maximum(r / w - np.abs(u), 0)) ** 2)
                    else:
                        x = np.exp(-x * x)
                    d[m] += h * x * run
        return d

    def __call__(self, P, N, arms, legs):
        Q, n = left(P), np.stack([N[:, 0], np.where(P[:, 1] < 0, -N[:, 1], N[:, 1]), N[:, 2]], 1)
        s = self.seed
        Q = Q + np.stack([noise(P, .9, s + 3 + i, 1) for i in range(3)], 1) * .030                                     # nobody is a drawing
        d = self.shapes(Q, n)
        loud = 1 + .22 * noise(P, 1.3, s + 9, 1)
        M = self.sharp
        for c, rows, w in (("arm", ARM, arms), ("leg", LEG, legs)):
            m = np.nonzero(w > .03)[0]
            if len(m):
                a, t, r, _ = self.m.coords(Q[m], c)
                t = t / self.m.len[c]
                d[m] += (bellies(rows, t, a, r) - .20) * M * 1.35 * step(w[m], .03, .45)
                d[m] *= 1 - step(w[m], .3, .7) * step(t, *((.83, .885) if c == "arm" else (.86, .905)))     # hands and feet have their own
        d = d * loud
        if self.fat > .3:                                       # soft pads
            d += (self.fat - .3) * .5 * noise(P, 1.6, s + 21, 1)
        d += .035 * noise(P, .55, s + 33, 1)
        d *= 1 - step(P[:, 2], 11.0, 11.3)
        return np.clip(d, -1.0, 1.0)


# ---------------------------------------------------------------- a finer mesh where it is needed
def split(T, E, on, mid):
    """triangles T with edge numbers E (ab, bc, ca); edges that are `on` get the new point mid[edge]"""
    k = on[E]
    n = k.sum(1)
    out = [T[n == 0]]
    m = np.nonzero(n == 1)[0]
    r = np.argmax(k[m], 1)
    A = lambda X, m, i: X[m, i % 3]
    a, b, c, e = A(T, m, r), A(T, m, r + 1), A(T, m, r + 2), mid[A(E, m, r)]
    out += [np.stack([a, e, c], 1), np.stack([e, b, c], 1)]
    m = np.nonzero(n == 2)[0]
    r = np.argmin(k[m], 1) + 1                                  # ab and bc are split, ca is not
    a, b, c, e, g = A(T, m, r), A(T, m, r + 1), A(T, m, r + 2), mid[A(E, m, r)], mid[A(E, m, r + 1)]
    out += [np.stack([e, b, g], 1), np.stack([a, e, g], 1), np.stack([a, g, c], 1)]
    m = np.nonzero(n == 3)[0]
    a, b, c, e, g, h = T[m, 0], T[m, 1], T[m, 2], mid[E[m, 0]], mid[E[m, 1]], mid[E[m, 2]]
    out += [np.stack([a, e, h], 1), np.stack([e, b, g], 1), np.stack([h, g, c], 1), np.stack([e, g, h], 1)]
    return np.concatenate(out)


def finer(V, N, T, X, fn, eps=.02, least=.028, rounds=3):
    """splits edges where the relief fn(points, normals, X) bends more than eps cm between their ends. X: other values per point, interpolated. Gives V, N, T, X, relief"""
    d = fn(V, N, X)
    for _ in range(rounds):
        e = np.concatenate([T[:, (0, 1)], T[:, (1, 2)], T[:, (2, 0)]])
        e, back = np.unique(np.sort(e, 1), axis=0, return_inverse=True)
        E = back.reshape(-1).reshape(3, -1).T
        a, b = e.T
        ab, nn = V[b] - V[a], N[b] - N[a]
        l = np.linalg.norm(ab, axis=1)
        n = unit(N[a] + N[b])
        q = (V[a] + V[b]) / 2 + n * ((ab * nn).sum(1) / 8)[:, None]
        x = (X[a] + X[b]) / 2
        g = fn(q, n, x)
        on = (np.abs(g - (d[a] + d[b]) / 2) > eps * np.minimum(1.6, .06 / l) ** .5) & (l > least)
        for _ in range(2):                                      # the longest side first: no thin triangles
            m = on[E].any(1)
            long = E[np.arange(len(E)), np.argmax(l[E], 1)]
            on[long[m]] = True
        if not on.any():
            break
        new = np.full(len(e), -1)
        new[on] = len(V) + np.arange(on.sum())
        T = split(T, E, on, new)
        V, N, X, d = np.concatenate([V, q[on]]), np.concatenate([N, n[on]]), np.concatenate([X, x[on]]), np.concatenate([d, g[on]])
    return V, N, T, X, d


_maps = {}


def mapped(b):
    k = repr(b.key)
    if k not in _maps:
        _maps.clear() if len(_maps) > 8 else None
        _maps[k] = Map(b)
    return _maps[k]


def form(b, muscle, fat, age, seed=0, tris=60000):
    """the whole nude body of b with its relief: Part with weights; at: base (smooth place), up (normal there), d (relief in units)"""
    fem = b.build.get("female", 0)

    def make():
        m, p = mapped(b), b.part
        R = Relief(m, muscle, fat, age, fem, seed)
        keys = list(p.w)
        X = np.stack([p.w[k] for k in keys] + [m.arms, m.legs], 1).astype(np.float32)
        t = p.lv[p.tris()[0]]
        V, N, T, X, d = finer(p.v, p.normals(), t, X, lambda P, n, x: R(P, n, x[:, -2], x[:, -1]))
        q = Part(V + N * (d * CM)[:, None], T, mat="skin #b98463", w={k: X[:, i] for i, k in enumerate(keys)}, at=dict(base=V, up=N, d=d * CM))
        if tris and len(T) > tris:
            q = q.decimate(tris / len(T))
        return q
    return cached("flesh", (SRC, b.key, round(muscle, 2), round(fat, 2), round(age, 2), seed, tris), make).copy()


SRC = hashlib.md5(open(os.path.abspath(__file__), encoding="utf8").read().split("\ndef mapped(")[0].encode()).hexdigest()


# ---------------------------------------------------------------- hands, feet and neck
def around_neck(P):
    from . import head
    z = P[:, 2]
    e = np.stack([P[:, 0] - (head.O[0] + CM * (-1.8 + ((z - head.O[2]) / CM + 4.5) * .37)), P[:, 1], 0 * z], 1)
    return np.degrees(np.arctan2(e[:, 1], e[:, 0])), z, np.linalg.norm(e, axis=1), unit(e)


def meet(V, T, on, V2, T2, coords, s1, reach=4.0):
    """moves the points `on` of the skin V, T onto a finished piece V2, T2 (hand, foot, head) whose own skin is there from the way s1 on; behind that the skin dives below the piece. Gives V and how far behind the seam each point is, in cm"""
    def sheet(a, s, r, t):
        t = t[((s[t] > s1 - .3) & (s[t] < s1 + .5)).any(1)]
        A = a[t]
        A = A + 360 * np.round((A[:, :1] - A) / 360)
        Q, R = np.stack([A, s[t]], -1), r[t]
        return Sheet(np.concatenate([Q, Q + (360, 0), Q - (360, 0)]), np.concatenate([R] * 3)[..., None], (-200, s1 - .2), (200, s1 + .4), (6, .02), np.concatenate([R] * 3))
    a, s, r, _ = coords(V2)
    F = sheet(a, s, r, T2)
    a, s, r, e = coords(V)
    m = on & (s > s1 - reach * CM)
    G = sheet(a, s, r, T[on[T].all(1)])
    a, s, r, e = a[m], s[m], r[m], e[m]
    x = (s - s1) / CM
    one = np.full(len(a), s1)
    d = (F(a, one) - G(a, one))[:, 0]
    new = np.where(x < 0, r + d * step(x, -reach, 0), F(a, np.minimum(s, s1 + .35))[:, 0] - CM * (.03 * np.clip(x / .6, 0, 1) + .28 * step(x, .5, 1.6)))
    new = np.where(x > 3, np.minimum(new, r), new)
    V, far = V.copy(), np.full(len(V), -99.0)
    V[m] += e * (new - r)[:, None]
    far[m] = x
    return V, far


def join_up(p, b, hands=True, feet=True, neck=True, rig_name=None, female=0.0):
    """the skin p runs smoothly into limbs.hands, limbs.feet and the head of people.face"""
    from . import head, limbs
    rg = {"rig_name": rig_name} if rig_name else {}
    T = p.lv.reshape(-1, 3)
    m = mapped(b)
    arms = sum(x for k, x in p.w.items() if k[1:] in ("Arm", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand"))
    legs = sum(x for k, x in p.w.items() if k[1:] in ("Leg", "Shin", "Foot", "Toe1"))
    drop = np.zeros(len(p.v), bool)
    for want, c, w, piece, more in ((hands, "arm", arms, lambda: limbs.hands(side="L", female=female, **rg), 1.75), (feet, "leg", legs, lambda: limbs.feet(side="L", female=female, **rg), 1.95)):
        if not want:
            continue
        q = piece()
        T2 = q.lv[q.tris()[0]]
        s0 = m.coords(q.v, c)[1].min()

        def coords(P):
            a, s, r, e = m.coords(left(P), c)
            return a, s, r, e * np.stack([np.ones(len(P)), np.where(P[:, 1] < 0, -1, 1), np.ones(len(P))], 1)
        p.v, x = meet(p.v, T, w > .6, q.v, T2, coords, s0 + more * CM)
        drop |= x > 2.6
    if neck:
        t = head.template(1.0)
        q = head.place(head.morph(t["v"], {**head.FACE, **b.face}))
        full = q[np.abs(t["v"][:, 2] + 9.85) < .25, 2].mean()   # from here up the head has its whole width
        p.v, x = meet(p.v, T, p.v[:, 2] > 10.9, q, t["f"], around_neck, min(full, 11.40), 3.0)
    if drop.any():
        p = p.keep(~drop[T].all(1))
    return p


# ---------------------------------------------------------------- the skin unrolled: one picture for a whole body
ATLAS = (2048, 2048)
#        chart: x, y, width, height in the picture, angles, ways (heights on the trunk, shares on limbs)
RECT = {0: (0, 0, 1152, 1040, -186, 186, 5.6, 11.5), 1: (1160, 0, 436, 940, -190, 190, -.17, 1.0), 2: (1604, 0, 436, 940, -190, 190, -.17, 1.0),
        3: (0, 1048, 636, 1000, -190, 190, -.17, 1.0), 4: (644, 1048, 636, 1000, -190, 190, -.17, 1.0)}
NAME = {0: "trunk", 1: "arm", 2: "arm", 3: "leg", 4: "leg"}


def charts(p):
    """chart of every face: trunk, left and right arm, left and right leg"""
    g = lambda names: sum((x for k, x in p.w.items() if k[1:] in names), np.zeros(len(p.v)))
    n = np.diff(p.fs)
    mean = lambda x: np.add.reduceat(x[p.lv], p.fs[:-1]) / n
    a, l, y = mean(g(("Arm", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand"))), mean(g(("Leg", "Shin", "Foot", "Toe1"))), mean(p.v[:, 1])
    return np.where(a > .5, np.where(y > 0, 1, 2), np.where(l > .5, np.where(y > 0, 3, 4), 0))


def unroll(p, m):
    """uv of the skin p in the picture; p.at["base"] = places on the smooth body"""
    P, ch, n = p.at["base"], charts(p), np.diff(p.fs)
    cc = np.repeat(ch, n)
    uv = np.zeros((len(p.lv), 2))
    for c, (x, y, w, h, a0, a1, s0, s1) in RECT.items():
        i = np.nonzero(cc == c)[0]
        if not len(i):
            continue
        Q = P[p.lv[i]]
        a, s = m.coords(Q if c == 0 else left(Q), NAME[c])[:2]
        ref = np.zeros(len(p.lv))
        ref[i] = a
        ref = np.repeat(ref[p.fs[:-1]], n)[i]                   # all corners of a face on the same side of the seam
        a = a + 360 * np.round((ref - a) / 360)
        s = s / m.len.get(NAME[c], 1.0)
        uv[i] = np.stack([x + (a - a0) / (a1 - a0) * w, y + (s - s0) / (s1 - s0) * h], 1)
    return uv / ATLAS


class Canvas:
    """places on the skin that can be painted: the points of the picture (Canvas.of(map)) or of a mesh (Canvas.on(part, map, kind)). P, N places and normals; a angle; s height or share; u, v way across and along in cm;
    chart 0 trunk 1 2 arms 3 4 legs 5 head. Results: col (screen colours), cov (0-1), high (cm), dull (0 ink .. 1 dry paint)"""

    def __init__(self, m, P, N, a, s, r, chart, skin=(.6, .4, .3), seed=0, edge=.045):
        n = len(P)
        self.m, self.P, self.N, self.a, self.s, self.chart, self.skin, self.seed, self.edge = m, P.astype(np.float32), N, a, s, chart, np.array(skin, float), seed, edge
        L = np.array([1, m.len["arm"], m.len["arm"], m.len["leg"], m.len["leg"], 1])[chart] / CM
        self.u, self.v = (np.radians(a) * r / CM).astype(np.float32), (s * L).astype(np.float32)
        self.col, self.cov, self.high, self.dull = np.zeros((n, 3), np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)

    @classmethod
    def of(cls, m, k=1.0, **kw):
        """k: share of the full size of the picture (1, .75, .5, .25)"""
        out, spots, W = [], [], int(ATLAS[0] * k)
        for c, (*box, a0, a1, s0, s1) in RECT.items():
            x, y, w, h = (int(round(q * k)) for q in box)
            S = m.sheet[NAME[c]]
            gx, gy = np.meshgrid(np.arange(w), np.arange(h))
            a, s = (a0 + (gx.ravel() + .5) / w * (a1 - a0)).astype(np.float32), (s0 + (gy.ravel() + .5) / h * (s1 - s0)).astype(np.float32)
            l = s * m.len.get(NAME[c], 1.0)
            ok = S(a, l, S.mask[..., None].astype(np.float32))[:, 0] > .01
            a, s, l = a[ok], s[ok], l[ok]
            q = S(a, l)
            if c in (2, 4):
                q = q * (1, -1, 1, 1, -1, 1, 1)
            out.append((q[:, :3], unit(q[:, 3:6]).astype(np.float32), a, s, q[:, 6], np.full(len(a), c, np.int8)))
            spots.append((gy.ravel()[ok] + y) * W + gx.ravel()[ok] + x)
        self = cls(m, *[np.concatenate(z) for z in zip(*out)], **{"edge": .045 / k, **kw})
        self.spots, self.shape = np.concatenate(spots), (int(ATLAS[1] * k), W)
        return self

    @classmethod
    def on(cls, p, m, kind, **kw):
        """kind: hands, feet or face"""
        P, N = p.v, p.normals()
        y = P[:, 1]
        if kind == "face":
            from . import head
            q = head.unplace(P)
            return cls(m, P, N, np.degrees(np.arctan2(q[:, 1], q[:, 0])), P[:, 2], np.hypot(q[:, 0], y / CM) * CM, np.full(len(P), 5), edge=.12, **kw)
        c = "arm" if kind == "hands" else "leg"
        a, s, r, _ = m.coords(left(P), c)
        return cls(m, P, N, a, s / m.len[c], r, np.where(y > 0, 1, 2) + 2 * (c == "leg"), edge=.10, **kw)

    # ---- choosing places
    def area(self, name="all"):
        """soft mask of a part of the body: all face head neck trunk chest belly back seat hips arms "upper arms" forearms hands legs thighs shanks feet left right front upper lower; several with + (and) or & (only where both)"""
        if "+" in name:
            return np.maximum.reduce([self.area(x.strip()) for x in name.split("+")])
        if "&" in name:
            return np.minimum.reduce([self.area(x.strip()) for x in name.split("&")])
        c, s, z, x = self.chart, self.s, self.P[:, 2], self.N[:, 0]
        arm, leg, head = (c == 1) | (c == 2), (c == 3) | (c == 4), c == 5
        lim = lambda on, lo, hi, e=.012: on * step(s, lo - e, lo + e) * (1 - step(s, hi - e, hi + e))
        tr = (c == 0) | (arm & (s < .06))
        q = {"all": lambda: np.ones(len(z)), "head": lambda: head * step(z, 11.2, 11.4), "face": lambda: head * step(self.P[:, 0], .95, 1.12) * step(z, 11.30, 11.42) * (1 - step(z, 12.62, 12.72)), "neck": lambda: step(z, 10.85, 11.0) * (1 - step(z, 11.35, 11.45)),
             "trunk": lambda: tr * step(z, 6.6, 6.9), "chest": lambda: tr * step(x, -.1, .15) * step(z, 8.55, 8.8), "belly": lambda: tr * step(x, -.1, .15) * step(8.9 - z, 0, .25) * step(z, 6.6, 6.9), "back": lambda: tr * step(-x, -.1, .15) * step(z, 7.0, 7.3),
             "seat": lambda: ((c == 0) | leg) * step(-x, -.1, .15) * step(z, 5.75, 6.0) * (1 - step(z, 7.2, 7.45)), "hips": lambda: ((c == 0) | leg) * step(z, 5.75, 6.0) * (1 - step(z, 7.4, 7.6)),
             "arms": lambda: lim(arm, .05, 9), "upper arms": lambda: lim(arm, .05, .46), "forearms": lambda: lim(arm, .52, 9), "hands": lambda: lim(arm, .95, 9), "legs": lambda: lim(leg, -.02, 9) if leg.any() else leg * 1.0,
             "thighs": lambda: lim(leg, -.02, .46), "shanks": lambda: lim(leg, .55, 9), "feet": lambda: lim(leg, .96, 9),
             "left": lambda: step(self.P[:, 1], -.02, .02), "right": lambda: step(-self.P[:, 1], -.02, .02), "front": lambda: step(x, -.15, .15), "upper": lambda: step(z, 7.55, 7.7), "lower": lambda: step(-z, -7.7, -7.55)}
        if name not in q:
            raise KeyError("no part of the body '%s'; known: %s" % (name, ", ".join(q)))
        return q[name]().astype(np.float32)

    def place(self, c, a, s, side=1):
        """one place and its normal; c as in Map.at; side -1 = the man's right"""
        p, n = self.m.at(c, np.array([a]), np.array([s]), True)
        f = np.array([1, side, 1])
        return p[0] * f, n[0] * f

    def decal(self, c, a, s, side=1, size=10.0, turn=0.0):
        """flat coordinates in cm round a place: numbers of the points, x to the right as seen from outside, y up; turn degrees to the left"""
        p, n = self.place(c, a, s, side)
        i = np.nonzero((np.abs(self.P - p.astype(np.float32)) < size * CM * 1.2).all(1))[0]
        i = i[self.N[i] @ n > .05]
        if c in ("arm", "leg"):                                 # rolled round the limb
            A, B, C = self.m.ax[c]
            ok = self.chart[i] == {"arm": 1, "leg": 3}[c] + (side < 0)
            i = i[ok]
            x = ((self.a[i] - a + 180) % 360 - 180) * (self.u[i] / np.where(np.abs(self.a[i]) < 1, 1e9, self.a[i])).max(initial=.01) * -side
            y = (s - self.s[i]) * self.m.len[c] / CM
        else:
            up = np.array([0, 0, 1.0]) - n * n[2]
            up = up / max(1e-6, np.linalg.norm(up))
            d = self.P[i] - p
            x, y = d @ np.cross(up, n) / CM, d @ up / CM
        q = math.radians(turn)
        return i, x * math.cos(q) + y * math.sin(q), y * math.cos(q) - x * math.sin(q)

    def scatter(self, area, gap, n=400, seed=0, tries=6000):
        """places spread evenly over an area (mask), at least gap cm apart: their numbers"""
        rng = np.random.default_rng(seed + self.seed)
        w = np.nonzero(area > .6)[0]
        if not len(w):
            return w
        w, out = rng.choice(w, min(tries, len(w)), replace=False), []
        Q = self.P[w]
        free = np.ones(len(w), bool)
        for k in range(len(w)):
            if free[k]:
                out.append(w[k])
                free &= ((Q - Q[k]) ** 2).sum(1) > (gap * CM) ** 2
                if len(out) >= n:
                    break
        return np.array(out, int)

    def streak(self, i=slice(None), wide=.8, long=9.0, seed=0, octaves=2):
        """noise drawn out along the limb, like fingers wiping"""
        R = np.array((13, 4.4, 4.4, 6.6, 6.6, 8.5), np.float32)[self.chart[i]] / wide
        q = np.radians(self.a[i]).astype(np.float32)
        return noise(np.stack([np.cos(q) * R + self.chart[i] * 9.7, np.sin(q) * R, self.v[i] / long], 1), 1.0, seed + self.seed, octaves)

    def rough_edge(self, i, d, by=.25, size=1.2, seed=0):
        """distance d (cm) with an uneven border as drawn by a finger"""
        return d + by * noise(self.P[i], size * CM, seed + self.seed, 2)

    # ---- painting
    def lay(self, i, k, color, high=0.0, dull=1.0):
        """paint of a colour with cover k (0-1) on the points i (None = all)"""
        i = slice(None) if i is None else i
        c = np.array(hexa(color), np.float32) if isinstance(color, str) else np.asarray(color, np.float32)
        k = np.clip(k, 0, 1).astype(np.float32)
        old = self.cov[i]
        new = old + k - old * k
        w = np.where(new > 1e-4, k / np.maximum(new, 1e-4), 1)
        self.col[i] = self.col[i] * (1 - w[:, None]) + c * w[:, None]
        self.dull[i] = self.dull[i] * (1 - w) + dull * w
        self.cov[i] = new
        if np.ndim(high) or high:
            self.high[i] += high * k

    def ink(self, d, soft=None):
        """cover from a distance in cm (inside < 0)"""
        e = soft or self.edge
        return step(-d, -e, e)

    def lines(self, L, w, i=None):
        """distance in cm to a line of places L (units) less half its width w: numbers, distance, share of the way"""
        R = np.max(w) * CM + .12
        k = np.nonzero(((self.P > L.min(0) - R) & (self.P < L.max(0) + R)).all(1))[0]
        r, t, _, _ = near(self.P[k], L)
        W = np.interp(t, np.linspace(0, 1, len(w)), w) if np.ndim(w) else w
        return k, r / CM - W / 2, t

    def path(self, c, pts, side=1, n=None, straight=False):
        """a line over the skin through places (a, s)"""
        if straight:
            q = np.asarray(pts, float)
            P = np.concatenate([np.linspace(x, y, 9)[:-1] for x, y in zip(q[:-1], q[1:])] + [q[-1:]])
        else:
            P = path(pts, n or len(pts) * 8)
        return self.m.at(c, P[:, 0], P[:, 1]) * (1, side, 1)


def hexa(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


# ---- flat shapes: distance in cm (inside < 0)
def seg2(x, y, a, b, w):
    d = np.array(b, float) - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(1e-9, d @ d), 0, 1)
    w = w if np.isscalar(w) else w[0] + (w[1] - w[0]) * t
    return np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1]) - w / 2


def poly2(x, y, pts):
    """closed outline"""
    p = np.array(pts, float)
    q = np.roll(p, -1, 0)
    d, s = np.full(len(x), 1e9), np.zeros(len(x), bool)
    for a, b in zip(p, q):
        d = np.minimum(d, seg2(x, y, a, b, 0))
        s ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
    return np.where(s, -d, d)


def spiral2(x, y, R, pitch, w, turn=0.0, arms=2, way=1):
    """distance to the lines (width w) of a spiral with some arms inside radius R"""
    r, q = np.hypot(x, y), np.arctan2(y, x) * way + turn
    f = (r / pitch - q / (2 * np.pi) * 1.0) * arms
    d = np.abs(f - np.round(f)) * pitch / arms - w / 2
    return np.maximum(d, r - R)


def palm2(x, y, k=1.0, left_=False):
    """print of a hand, 18 cm long"""
    x = (-x if left_ else x) / k
    y = y / k
    d = np.minimum(np.hypot(x / 4.0, (y + 2.6) / 4.4) * 4.2 - 4.1, np.hypot((x - 2.2) / 2.2, (y + 3.9) / 3.0) * 2.4 - 2.3)
    d = np.maximum(d, 1.0 - np.hypot(x + .8, y + 3.2) * .9)                      # the hollow of the hand does not touch
    for a, b, w in (((-3.0, 1.2), (-4.5, 6.2), 1.55), ((-1.1, 2.0), (-1.7, 8.3), 1.75), ((.9, 2.1), (1.2, 9.0), 1.8), ((2.8, 1.6), (3.9, 7.9), 1.7), ((3.4, -2.6), (7.2, 1.4), 1.9)):
        d = np.minimum(d, seg2(x, y, a, b, (w * .82, w)))
    return d * k


# ================================================================ paint, tattoos, scars: fn(canvas, colours, options)
WHITE, RED, YELLOW, BLACK, INK = "#ddd8cc", "#8e2a1c", "#c99a2e", "#1c1816", "#1d2a30"


def smear(c, colors, on="all", amount=.7, thin=.35, wide=1.1, long=6.0, dull=1.0, size=6.0, high=.02, **o):
    """something wiped on by hand: a thin film with thicker strokes, worn through in places"""
    k = c.area(on)
    i = np.nonzero(k > .02)[0]
    if not len(i):
        return
    blot = noise(c.P[i], size * CM, c.seed + 5, 3)
    n = .76 * blot + .24 * c.streak(i, wide, long, 6)
    f = step(n, -amount * .95 + .10, .75 - amount * .55)
    g = step(c.streak(i, wide * .4, long * .7, 8, 1), -.8, .5)
    edge = np.where(k[i] > .995, 1, step(k[i] + .45 * blot, .30, .85))                    # the border is as uneven as the rest
    tone = 1 + .10 * noise(c.P[i], 1.4 * CM, c.seed + 6, 2)[:, None]
    c.lay(i, edge * np.clip(thin * amount + (1 - thin * amount) * f * (.62 + .38 * g), 0, 1) * o.get("strength", .86), np.clip(np.array(hexa(colors[0])) * tone, 0, 1), high=high * f, dull=dull)


def clay(c, colors, on="all", **o):
    """white clay (Zulu, Congo, Akan)"""
    smear(c, colors or [WHITE], on, **o)


def boreh(c, colors, on="all", **o):
    """yellow paste of rice powder and turmeric (Java)"""
    smear(c, colors or ["#cf9f35"], on, **{**dict(amount=.8, thin=.7, strength=.62, dull=.55, high=0), **o})


def ochre(c, colors, on="all", **o):
    """red earth with fat (kokowai of the Maori, Comanche, Congo camwood)"""
    smear(c, colors or ["#7c2f1b"], on, **{**dict(amount=.85, thin=.75, strength=.68, dull=.35, high=0), **o})


def ash(c, colors, on="all", bars=1, **o):
    """ash of the Indian ascetics, with three lines over chest, arms and brow"""
    smear(c, colors or ["#b3aca0"], on, **{**dict(amount=.85, thin=.7, strength=.8, dull=1.0, high=.005), **o})
    if bars:
        for ch, pts in (("front", [(-.75, 9.75), (0, 9.72), (.75, 9.75)]), ("arm", [(-40, .25), (30, .25), (100, .25)]), ("arm", [(-40, .70), (30, .70), (100, .70)])):
            for q in (-1, 0, 1):
                for sd in (1, -1) if ch == "arm" else (1,):
                    d = q * (.018 if ch == "arm" else .10)
                    i, r, t = c.lines(c.path(ch, [(a, z + d) for a, z in pts], sd), .9)
                    c.lay(i, c.ink(c.rough_edge(i, r, .15, .8), .1) * step(t, 0, .06) * step(t, 1, .94) * .85, "#e4dfd4")


def soot(c, colors, on="hands+forearms+face+chest", amount=.45, **o):
    """powder and smoke on gunners"""
    k = c.area(on)
    i = np.nonzero(k > .02)[0]
    n = .6 * noise(c.P[i], 5 * CM, c.seed + 2, 3) + .4 * c.streak(i, 1.2, 6, 3)
    c.lay(i, k[i] * step(n, .35 - amount, 1.0 - amount * .6) * .62, (colors or ["#171412"])[0], dull=.7)


def mud(c, colors, on="all", amount=.6, **o):
    """camouflage of mud: thick blotches, dry and cracked, lighter at the rims"""
    wet, dry = (list(colors or []) + ["#3d3022", "#85755a"][len(colors or []):])[:2]
    k = c.area(on)
    i = np.nonzero(k > .02)[0]
    if not len(i):
        return
    P = c.P[i]
    n = .7 * noise(P, 7 * CM, c.seed + 4, 3) + .3 * c.streak(i, 1.4, 6, 5)
    f = step(n, .42 - amount, .62 - amount)
    crack = step(np.abs(noise(P, 1.1 * CM, c.seed + 8, 2)), .02, .07)
    m = step(n, .55 - amount, 1.25 - amount)[:, None] * .75 + .25 * step(noise(P, 2 * CM, c.seed + 9, 2), -.5, .5)[:, None]
    c.lay(i, k[i] * .38, dry, dull=.9)
    c.lay(i, k[i] * f * (.55 + .4 * crack), np.array(hexa(dry)) * (1 - m) + np.array(hexa(wet)) * m, high=.10 * crack, dull=1.0)


def hail(c, colors, on="chest+back+arms+face", gap=6.5, size=1.9, **o):
    """hail stones: white spots dabbed on with the finger tips"""
    rng = np.random.default_rng(c.seed + 3)
    for j in c.scatter(c.area(on), gap if c.chart[0] != 5 else gap * .5, 300, 7):
        r = size * CM * rng.uniform(.75, 1.15) / 2 * (.7 if c.chart[j] == 5 else 1)
        i = np.nonzero((np.abs(c.P - c.P[j]) < r * 1.7).all(1))[0]
        d = np.linalg.norm(c.P[i] - c.P[j], axis=1) / CM - r / CM
        c.lay(i, c.ink(c.rough_edge(i, d, .16, .7), .08) * (.72 + .28 * step(noise(c.P[i], .5 * CM, 5, 1), -.6, .2)), (colors or [WHITE])[0], high=.03)


def zig(a0, a1, t0, t1, n, wide):
    return [(a0 + (a1 - a0) * k / n + (wide if k % 2 else -wide), t0 + (t1 - t0) * k / n) for k in range(n + 1)]


def lightning(c, colors, on="arms+face", width=1.5, side=0, **o):
    """lightning: zigzag lines down the arms (or legs, chest) and over the face"""
    col = (colors or [WHITE])[0]
    for name in on.split("+"):
        for s in (side,) if side else (1, -1):
            if name in ("arms", "legs", "chest", "back"):
                ch, pts = dict(arms=("arm", zig(62, 60, .10, .88, 9, 17)), legs=("leg", zig(35, 20, .06, .90, 11, 12)), chest=("front", [(.95, 10.35), (.55, 9.95), (.85, 9.75), (.42, 9.30), (.72, 9.12), (.35, 8.60)]),
                               back=("back", [(.95, 10.2), (.5, 9.8), (.85, 9.55), (.4, 9.05), (.7, 8.8), (.35, 8.3)]))[name]
                i, d, t = c.lines(c.path(ch, pts, s, straight=True), width * (1 - .0 * s))
                c.lay(i, c.ink(c.rough_edge(i, d, .14, .9), .08) * .93, col, high=.02)
            elif name == "face" and c.chart[0] == 5 and s == (side or 1):
                i, x, y = facexy(c)
                d = np.minimum.reduce([seg2(x, y, a, b, .75) for a, b in zip([(2.4, 7.2), (4.3, 5.2), (3.2, 3.9), (5.3, .8), (3.6, -.4), (5.0, -3.0), (3.4, -4.4)], [(4.3, 5.2), (3.2, 3.9), (5.3, .8), (3.6, -.4), (5.0, -3.0), (3.4, -4.4), (4.0, -7.2)])])
                c.lay(i, c.ink(d, .12) * .9, col)


def facexy(c):
    """points on the front of the face: numbers, x to the man's left and height in cm (eyes at 1.9, mouth at -5, chin -9, brow 6)"""
    from . import head
    q = head.unplace(c.P)
    i = np.nonzero((c.chart == 5) & (q[:, 0] > 3.0))[0]
    return i, q[i, 1], q[i, 2]


def prints(c, colors, at=("chest", "shoulder"), size=1.0, **o):
    """prints of hands. at: chest, shoulder, back, thigh, belly, face"""
    spots = dict(chest=("front", .55, 9.72, -1, 12), shoulder=("arm", 70, .15, 1, 8), back=("back", .55, 9.6, 1, -10), thigh=("leg", 55, .20, 1, 10), belly=("front", .3, 8.35, 1, 25), chest2=("front", .60, 9.70, 1, -14), back2=("back", .6, 9.5, -1, 14), thigh2=("leg", 55, .2, -1, -10))
    for n, w in enumerate(at.split("+") if isinstance(at, str) else at):
        col = (colors or [RED])[n % len(colors or [1])]
        if w == "face":
            if c.chart[0] == 5:
                i, x, y = facexy(c)
                d = palm2(x * .98 - .3, y + 4.6, .92)
                c.lay(i, c.ink(d, .15) * .85, col)
            continue
        ch, a, s, sd, turn = spots[w]
        i, x, y = c.decal(ch, a, s, sd, 13, turn)
        d = c.rough_edge(i, palm2(x, y, size, sd < 0), .16, .8)
        c.lay(i, c.ink(d, .09) * (.55 + .45 * step(noise(c.P[i], .7 * CM, 9, 2) + .25 * np.clip(-d, 0, 1), -.5, .15)), col, high=.015)


def halves(c, colors, on="trunk+arms+face+neck", way="sides", **o):
    """one half red, the other yellow; way: sides or levels (upper and lower)"""
    col = (list(colors or []) + [RED, YELLOW][len(colors or []):])[:2]
    k = c.area(on)
    i = np.nonzero(k > .02)[0]
    x = (c.P[i, 1] if way == "sides" else c.P[i, 2] - 9.0) / CM + .35 * noise(c.P[i], 2.2 * CM, 3, 2)
    for s, q in ((1, col[0]), (-1, col[1])):
        blot = noise(c.P[i], 6 * CM, 11, 3)
        n = .6 * blot + .4 * c.streak(i, .8, 7, 12)
        c.lay(i, np.where(k[i] > .995, 1, step(k[i] + .45 * blot, .30, .85)) * c.ink(-s * x, .12) * (.50 + .38 * step(n, -.7, .3)), q, dull=.8)


def circles(c, colors, at="chest+back", size=5.2, rings=2, rays=0, **o):
    """rings round the breasts or a sun on chest and back"""
    col = colors or [YELLOW, RED]
    P = dict(chest=[("front", .64, 9.62, 1), ("front", .64, 9.62, -1)], sun=[("front", 0, 9.75, 1)], back=[("back", 0, 9.75, 1)], shoulder=[("arm", 75, .12, 1), ("arm", 75, .12, -1)], belly=[("front", 0, 7.95, 1)], thigh=[("leg", 45, .2, 1), ("leg", 45, .2, -1)])
    for w in at.split("+"):
        for ch, a, s, sd in P[w]:
            i, x, y = c.decal(ch, a, s, sd, size * 2.2)
            r = np.hypot(x, y)
            for k in range(rings):
                R = size * (1 - .42 * k)
                c.lay(i, c.ink(c.rough_edge(i, np.abs(r - R) - .55, .14, .8), .08) * .92, col[k % len(col)], high=.02)
            if rays:
                q = np.arctan2(y, x) * rays / (2 * np.pi)
                d = np.abs(q - np.round(q)) * 2 * np.pi / rays * r - .38 * np.clip((size * 1.65 - r) / size + .35, .1, 1)
                c.lay(i, c.ink(np.maximum(d, np.maximum(size * 1.12 - r, r - size * 1.65)), .08) * .9, col[0], high=.02)


def bars(c, colors, on="arms+shanks", n=4, width=1.4, **o):
    """bands round arms and legs (coup marks)"""
    span = dict(arms=((1, 2), .20, .42), forearms=((1, 2), .60, .84), shanks=((3, 4), .60, .84), thighs=((3, 4), .16, .38), legs=((3, 4), .14, .84))
    for w in on.split("+"):
        ch, a, b = span[w]
        i = np.nonzero(np.isin(c.chart, ch))[0]
        for k, t in enumerate(np.linspace(a, b, int(n))):
            L = c.m.len[NAME[ch[0]]] / CM
            j = i[np.abs(c.s[i] - t) * L < width * 1.4]
            c.lay(j, c.ink(c.rough_edge(j, np.abs(c.s[j] - t) * L - width / 2, .22, 1.6, k), .08) * .92, (colors or [BLACK])[k % len(colors or [1])], high=.015)


def war(c, colors, style="jaw", **o):
    """faces of the Plains. style: jaw (lower half), eyes (band over the eyes), cheeks (three lines), brow, nose; several with +"""
    if c.chart[0] != 5:
        return
    i, x, y = facexy(c)
    e = .2 * noise(c.P[i], 1.5 * CM, 3, 2)
    for k, w in enumerate(style.split("+")):
        d = dict(jaw=lambda: y + 2.6, eyes=lambda: np.abs(y - 1.8) - 1.75, brow=lambda: 4.0 - y, nose=lambda: np.abs(x) - .9, cheeks=lambda: np.minimum.reduce([seg2(np.abs(x), y, (2.6, -.6 - q * 1.35), (6.8, .5 - q * 1.35), .6) for q in range(3)]))[w]()
        c.lay(i, c.ink(d + e, .16) * .86 * (1 - step(y, 7.2, 8.0)), (colors or [BLACK, RED])[k % len(colors or [1, 2])], dull=.8)


def baluba(c, colors, on="face+chest+arms", **o):
    """white clay and red camwood of the Congo basin: ringed eyes, lines of dots over chest and arms"""
    w, r = (list(colors or []) + [WHITE, "#a8402a"][len(colors or []):])[:2]
    if c.chart[0] == 5:
        i, x, y = facexy(c)
        ax = np.abs(x)
        c.lay(i, c.ink(y + 3.2 + .2 * noise(c.P[i], CM, 2, 1), .2) * .8, r, dull=.8)
        c.lay(i, c.ink(np.hypot((ax - 3.1) / 2.5, (y - 1.8) / 2.0) * 2.2 - 2.2, .15) * .88, w)
        c.lay(i, c.ink(np.maximum(ax - .55, np.maximum(-2.4 - y, y - 7.3)), .12) * .88, w)
        for q in range(4):
            c.lay(i, c.ink(np.hypot(ax - 1.7 - q * 1.35, y - 5.4 + q * .28) - .42, .1) * .88, w)
        c.lay(i, c.ink(np.minimum(seg2(ax, y, (3.2, -1.6), (6.3, -.6), .55), seg2(ax, y, (3.0, -2.8), (6.0, -2.2), .55)), .12) * .88, w)
        return
    smear(c, [w], "forearms+shanks", amount=.35, thin=.2)
    L = []
    for s in (1, -1):
        L += [(c.path("front", [(.10, 10.35), (.55, 9.95), (1.0, 10.05), (1.32, 10.35)], s), w, 1.5), (c.path("front", [(.10, 9.95), (.55, 9.55), (1.02, 9.68), (1.3, 9.95)], s), r, 1.5), (c.path("front", [(.22, 9.0), (.30, 8.5), (.30, 7.9), (.22, 7.4)], s), w, 1.4),
              (c.path("front", [(.55, 8.9), (.66, 8.45), (.66, 7.95), (.55, 7.5)], s), r, 1.4), (c.path("back", [(.30, 10.3), (.36, 9.6), (.36, 8.8), (.30, 8.0)], s), w, 1.5)]
        for t in (.18, .24, .62, .68):
            L.append((c.path("arm", [(a, t) for a in range(-180, 181, 30)], s, 40), w if t in (.18, .62) else r, 1.35))
    for line, col, gap in L:
        l = np.linalg.norm(np.diff(line, axis=0), axis=1).sum() / CM
        Q = path(line, max(3, int(l / gap)))
        for q in Q:
            i = np.nonzero((np.abs(c.P - q) < .75 * CM).all(1))[0]
            c.lay(i, c.ink(np.linalg.norm(c.P[i] - q, axis=1) / CM - .42, .08) * .92, col, high=.05)


def ghost(c, colors, **o):
    """Ghost Dance: red earth, a yellow sun on the breast, blue moon and stars"""
    r, y_, b = (list(colors or []) + ["#8a3220", "#cf9f35", "#2c4a6a"][len(colors or []):])[:3]
    smear(c, [r], "face+neck+chest+back+arms", amount=.75, thin=.75, strength=.6, dull=.8, high=0)
    if c.chart[0] == 5:
        i, x, y = facexy(c)
        c.lay(i, c.ink(np.maximum(np.hypot(x, y - 5.6) - 1.75, 1.7 - np.hypot(x - .75, y - 6.0)), .1) * .9, y_)
        for s in (1, -1):
            for q in range(2):
                c.lay(i, c.ink(seg2(x * s, y, (2.8, -1.2 - q * 1.5), (6.2, -.2 - q * 1.5), .6), .1) * .9, (y_, b)[q])
        return
    circles(c, [y_, b], "sun", 4.2, 2, 12)
    i, x, y = c.decal("back", 0, 9.8, 1, 13)
    c.lay(i, c.ink(np.maximum(np.hypot(x, y) - 6.5, 6.2 - np.hypot(x - 2.6, y - 1.4)), .09) * .9, b)
    for a, z, s in ((.72, 10.2, 1), (.72, 10.2, -1), (.82, 9.3, 1), (.82, 9.3, -1), (.5, 8.7, 1), (.5, 8.7, -1)):
        i, x, y = c.decal("front", a, z, s, 4)
        q = (np.arctan2(x, y) * 5 / (2 * np.pi)) % 1
        c.lay(i, c.ink(np.hypot(x, y) - 1.15 - .95 * np.abs(2 * q - 1) ** 1.6, .08) * .92, b if z != 9.3 else y_)


PAINT = dict(clay=clay, boreh=boreh, ochre=ochre, ash=ash, soot=soot, mud=mud, hail=hail, lightning=lightning, hands=prints, halves=halves, circles=circles, bars=bars, war=war, baluba=baluba, ghost=ghost, smear=smear)
SAME = {"white clay": "clay", "zulu": "clay", "congo": "baluba", "kokowai": "ochre", "red ochre": "ochre", "hand": "hands", "heyoka": "hail", "ghost dance": "ghost", "powder": "soot", "smoke": "soot", "mud camouflage": "mud", "turmeric": "boreh"}


# ---------------------------------------------------------------- tattoos
def puhoro(c, colors, low=.455, buttocks=1, legs=1, **o):
    """tattoo of the Maori warriors from the waist to the knees: spirals (rape) on the buttocks, on the thighs dark bands with fine lines of bare skin"""
    col = (colors or [INK])[0]
    z, back = c.P[:, 2], step(-c.N[:, 0], -.25, .05)
    leg = (c.chart == 3) | (c.chart == 4)
    top = np.where(c.chart == 0, step(z, 5.7, 5.9) * step(7.42 + .10 * (c.N[:, 0] < 0) - z, 0, .02), 0) * np.maximum(back, step(np.abs(c.P[:, 1]), .62, .66))
    k = np.maximum(top if buttocks else 0, leg * step(low - c.s, 0, .003) if legs else 0)
    i = np.nonzero(k > .01)[0]
    if not len(i):
        return
    P, sd = c.P[i], np.where(c.P[i, 1] < 0, -1, 1)
    a, v = np.radians(c.a[i]) * np.where(leg[i], 1, sd), c.v[i]
    along = np.where(leg[i], v, (6.62 - P[:, 2]) / CM)
    # flowing bands over the thigh: threes of fine bare lines, a row of teeth between them
    f = along + 3.4 * np.sin(a * 1.0 + .5) + 1.6 * np.sin(a * 2 - along * .11) + .25 * noise(P, 3 * CM, 4, 1)
    q = (f % 6.4)
    bare = np.minimum.reduce([np.abs(q - x) - .16 for x in (.6, 1.35, 2.1)])
    s = (c.u[i] * 1.0) % 1.5
    teeth = np.maximum(np.abs(q - 4.2) - .8 + 1.55 * np.abs(s - .75), -9)
    bare = np.minimum(bare, teeth * .75)
    # spirals
    spots = [("back", .60, 6.72, 9.6, 1)] + [("leg", 42, .165, 6.6, -1), ("leg", -28, .30, 5.2, 1), ("leg", 118, .31, 5.6, 1), ("leg", 195, .20, 5.0, -1), ("leg", 12, .405, 3.6, -1), ("leg", 85, .42, 3.4, 1)]
    look = np.full(len(c.P), 9.0, np.float32)
    look[i] = bare
    for ch, x0, s0, R, way in spots:
        if (ch == "back" and not buttocks) or (ch == "leg" and not legs):
            continue
        for sg in (1, -1):
            j, x, y = c.decal(ch, x0, s0, sg, R * 1.15)
            x = x * sg
            r = np.hypot(x, y)
            d = np.minimum(spiral2(x, y, R - .5, R * .42, .34, .6, 2, way), np.maximum(np.abs(r - R + .15) - .2, -9))
            look[j] = np.where(r < R, d, look[j])
    dots = c.ink(-look[i], .05)
    c.lay(i, k[i] * dots * .90, col, dull=0)
    j = np.nonzero(leg & (np.abs(c.s - low - .012) * c.m.len["leg"] / CM < 1))[0] if legs else []
    if len(j):
        c.lay(j, c.ink(np.abs(c.s[j] - low - .012) * c.m.len["leg"] / CM - .35) * .9, col, dull=0)


def rape(c, colors, **o):
    puhoro(c, colors, legs=0, **o)


def koru(c, colors, on="upper arms", **o):
    """band of running spirals between lines, round the arms (or thighs, shanks)"""
    col = (colors or [INK])[0]
    for w in on.split("+"):
        ch, t = {"upper arms": ("arm", .27), "arms": ("arm", .27), "forearms": ("arm", .68), "thighs": ("leg", .26), "shanks": ("leg", .68)}[w]
        L = c.m.len[ch] / CM
        i = np.nonzero((np.isin(c.chart, (1, 2) if ch == "arm" else (3, 4))) & (np.abs(c.s - t) * L < 4.4))[0]
        y = (t - c.s[i]) * L
        turn = 2 * np.pi * np.median(np.abs(c.u[i]) / np.maximum(np.radians(np.abs(c.a[i])), .02)) if len(i) else 1
        n = max(4, round(turn / 5.0))
        q = c.a[i] / 360 * n
        k = np.floor(q)
        x = (q - k - .5) * turn / n
        flip = np.where(k % 2 == 0, 1, -1)
        d = np.minimum.reduce([np.abs(np.abs(y) - 3.6) - .28, np.abs(np.abs(y) - 2.9) - .10, spiral2(x * flip, y * flip, 2.25, 1.9, .42, 1.2, 1), np.abs(y * flip - 2.2 * np.sin(x / (turn / n) * np.pi)) - .2])
        c.lay(i, c.ink(d) * .88, col, dull=0)


def sailor(c, colors, what="anchor+swallows", **o):
    """old blue tattoos of sailors and gunners: anchor cross heart star swallows dagger, several with +"""
    col = (colors or ["#24343d"])[0]
    S = lambda *q, w=.22: lambda x, y: np.minimum.reduce([seg2(x, y, a, b, w) for l in q for a, b in zip(l[:-1], l[1:])])
    arc = lambda x0, y0, r, a, b, n=9: [(x0 + r * math.cos(math.radians(t)), y0 + r * math.sin(math.radians(t))) for t in np.linspace(a, b, n)]
    bird = [(-3.0, 1.6), (-1.6, 1.2), (-.5, .3), (.2, .5), (1.4, 1.9), (2.6, 2.4), (1.6, 1.0), (.8, -.1), (1.5, -.5), (.6, -.6), (-.3, -.7), (-1.4, -2.0), (-1.1, -.9), (-2.2, -1.5), (-1.2, -.2), (-1.8, .5)]
    heart = [(0, -1.9)] + [(1.8 * math.sin(t) ** 3, 1.5 * math.cos(t) - .6 * math.cos(2 * t) - .25 * math.cos(3 * t)) for t in np.linspace(3.0, .15, 12)]
    D = dict(anchor=[(("arm", 55, .64, 1, 0), S([(0, 2.6), (0, -2.2)], [(-1.2, 1.8), (1.2, 1.8)], arc(0, -.4, 1.9, 200, 340), arc(0, 3.0, .45, 0, 360), [(-1.95, -.2), (-1.75, -1.1), (-1.0, -.75)], [(1.95, -.2), (1.75, -1.1), (1.0, -.75)], w=.3))],
             cross=[(("arm", 55, .66, -1, 0), S([(0, 2.4), (0, -2.2)], [(-1.2, 1.0), (1.2, 1.0)], w=.45))],
             heart=[(("arm", 60, .20, -1, 0), S(heart, [(-x, y) for x, y in heart], [(-2.8, 1.6), (2.8, -1.4)], w=.26))],
             star=[(("arm", 55, .58, 1, 0), lambda x, y: np.abs(poly2(x, y, [(r * math.sin(k * math.pi / 5), r * math.cos(k * math.pi / 5)) for k in range(10) for r in [1.7 if k % 2 == 0 else .7]])) - .12)],
             swallows=[(("front", .72, 10.15, s, 8 * s), (lambda s: lambda x, y: np.minimum(np.abs(poly2(x * s, y, bird)) - .12, np.maximum(poly2(x * s, y, bird), np.abs((x * s + y * 1.4) % .5 - .25) - .10)))(s)) for s in (1, -1)],
             dagger=[(("arm", -20, .66, 1, 0), S([(0, 3.0), (0, 1.2)], [(-1.1, 1.2), (1.1, 1.2)], [(-.35, 1.0), (0, -3.0), (.35, 1.0)], w=.26))])
    for w in what.split("+"):
        for (ch, a, s, sd, turn), fn in D[w]:
            i, x, y = c.decal(ch, a, s, sd, 5, turn)
            c.lay(i, c.ink(fn(x, y) + .03 * noise(c.P[i], .4 * CM, 2, 1), .06) * .78, col, dull=0)


def scarified(c, colors, style="chevrons+lozenge+arms", rise=.20, **o):
    """raised scars in patterns (Luba, Lunda, Akan). style: chevrons (breast), lozenge (round the navel), arms (rows), back"""
    col = np.array(hexa(colors[0])) if colors else np.clip(c.skin * .80 + .06, 0, 1)
    L = []
    for w in style.split("+"):
        for s in (1, -1):
            if w == "chevrons":
                L += [c.path("front", [(0, z), (.45, z + .30), (.92, z + .42)], s) for z in (9.05, 9.30, 9.55)]
            elif w == "lozenge":
                L += [c.path("front", [(0, 7.76 + q), (q * .85, 7.76), (0, 7.76 - q)], s, straight=True) for q in (.32, .52, .72)]
            elif w == "arms":
                L += [c.path("arm", [(a, .12), (a, .22), (a, .33)], s) for a in (35, 52, 69, 86)]
            elif w == "back":
                L += [c.path("back", [(y, 10.1), (y + .04, 9.5), (y, 8.9)], s) for y in (.22, .40, .58)]
    for l in L:
        n = int(np.linalg.norm(np.diff(l, axis=0), axis=1).sum() / CM / 1.05)
        for q in path(l, max(2, n)):
            i = np.nonzero((np.abs(c.P - q) < .8 * CM).all(1))[0]
            r = np.linalg.norm(c.P[i] - q, axis=1) / CM
            c.lay(i, np.exp(-(r / .34) ** 4) * .55, col, dull=0)
            c.high[i] += rise * np.exp(-(r / .36) ** 2)


def stripes(c, colors, on="chest", n=3, **o):
    """fine tattooed lines: from the throat over the breast (Osage, Comanche), or round the arms"""
    col = (colors or [INK])[0]
    for w in on.split("+"):
        for s in (1, -1):
            for k in range(int(n)):
                l = c.path("front", [(.10 + .12 * k, 10.5), (.22 + .20 * k, 10.0), (.30 + .28 * k, 9.45 + .05 * k)], s) if w == "chest" else c.path("arm", [(a, .30 + .022 * k) for a in range(-180, 181, 30)], s, 40)
                i, d, t = c.lines(l, .35)
                c.lay(i, c.ink(d) * .85, col, dull=0)


TATTOO = dict(puhoro=puhoro, rape=rape, koru=koru, sailor=sailor, scarification=scarified, stripes=stripes)
SAME_T = {"moko bands": "koru", "moko": "koru", "scars": "scarification", "luba": "scarification", "anchor": "sailor", "lines": "stripes"}


def scar(c, n, seed=0):
    """old wounds: cuts, a few round holes, slightly raised, paler and pinker than the skin"""
    rng = np.random.default_rng(seed + 31)
    col = np.clip(c.skin * np.array((1.16, 1.02, 1.0)) + .05, 0, 1)
    where = [("front", (-.9, .9), (8.0, 10.3)), ("front", (-.9, .9), (8.0, 10.3)), ("back", (-.9, .9), (8.0, 10.3)), ("arm", (20, 110), (.12, .85)), ("arm", (20, 110), (.5, .85)), ("leg", (-40, 80), (.12, .85))]
    for _ in range(int(n)):
        ch, A, S = where[rng.integers(len(where))]
        i, x, y = c.decal(ch, rng.uniform(*A), rng.uniform(*S), rng.choice((-1, 1)), 7, rng.uniform(-80, 80))
        if rng.random() < .25:
            d, h = np.hypot(x, y) - .55, -.10
        else:
            l, b, w = rng.uniform(2.0, 5.5), rng.uniform(-.8, .8), rng.uniform(.28, .5)
            q = np.clip(x / l, -1, 1)
            d, h = np.hypot(x - q * l, y - b * (1 - q * q)) - w / 2 * (1.1 - q * q * .7), .06
            if rng.random() < .4:                               # sewn up
                d = np.minimum(d, np.where(np.abs(x) < l * .9, np.maximum(np.abs((x + 9) % 1.1 - .55) - .07, np.abs(y - b * (1 - q * q)) - .55), 9))
        c.lay(i, c.ink(d + .06 * noise(c.P[i], .5 * CM, 3, 1), .09) * .62, col, dull=.0)
        c.high[i] += h * step(-d, -.12, .15)


def works(paint, tattoo, scars):
    """the list of things to draw: (function, colours, options)"""
    out = []
    for given, table, same in ((tattoo, TATTOO, SAME_T), (paint, PAINT, SAME)):
        for w in [given] if isinstance(given, (str, dict)) else given or []:
            if isinstance(w, dict):
                w = dict(w)
                out.append((table[same.get(w.pop("kind"), w.get("kind"))], w.pop("colors", []), w))
                continue
            for one in w.split(";"):
                words = one.split()
                name = " ".join(x for x in words if x[0] != "#" and "=" not in x)
                name, more = same.get(name, name), {}
                if name not in table:
                    raise KeyError("'%s' is not known; %s: %s (also %s)" % (name, "paint" if table is PAINT else "tattoo", ", ".join(table), ", ".join(same)))
                for x in words:
                    if "=" in x:
                        a, b = x.split("=", 1)
                        try:
                            more[a] = float(b)
                        except ValueError:
                            more[a] = b.replace("_", " ")
                if name == "sailor" and one.split()[0] == "anchor":
                    more.setdefault("what", "anchor")
                out.append((table[name], [x for x in words if x[0] == "#"], more))
    if scars:
        out.insert(0, (lambda c, col, **o: scar(c, scars, c.seed) if c.chart[0] != 5 and len(c.P) > 100000 else None, [], {}))
    return out


# ================================================================ what all skins share: veins, wrinkles, moles
VEINS = [("arm", [(32, .97), (20, .85), (8, .72), (4, .61), (12, .51), (28, .41), (36, .30), (47, .2), (32, .1), (20, .0)], .20, 1.0), ("arm", [(-150, .92), (-132, .77), (-104, .62), (-78, .49), (-72, .38), (-76, .3)], .18, .7),
         ("arm", [(6, .60), (-18, .535), (-58, .475)], .20, 1.0), ("arm", [(-72, .94), (-52, .81), (-36, .69), (-26, .585), (-20, .54)], .16, .9), ("arm", [(100, .92), (72, .81), (47, .71), (16, .63)], .17, .8), ("arm", [(62, .90), (50, .79), (24, .70), (8, .66)], .14, .6),
         ("arm", [(125, .88), (108, .76), (84, .67), (60, .60)], .14, .5), ("arm", [(-20, .80), (-6, .74), (4, .69)], .12, .5), ("arm", [(-6, .30), (10, .22), (26, .14)], .14, .4),
         ("leg", [(-55, .97), (-50, .88), (-70, .75), (-95, .62), (-112, .5), (-86, .38), (-56, .2)], .20, .55), ("leg", [(42, .96), (16, .86), (-9, .78), (-45, .70)], .17, .6), ("leg", [(70, .92), (45, .84), (30, .78), (12, .73)], .14, .5),
         ("leg", [(172, .86), (160, .73), (184, .60)], .16, .45), ("leg", [(-150, .81), (-131, .68), (-121, .58)], .16, .5), ("leg", [(-120, .72), (-140, .64), (-160, .60)], .13, .4), ("leg", [(30, .40), (44, .30), (36, .2)], .15, .25),
         ("front", [(1.28, 10.05), (1.02, 10.24), (.72, 10.32)], .16, .3), ("front", [(.44, 6.8), (.50, 7.1), (.42, 7.5), (.46, 7.8)], .15, .45), ("front", [(.25, 6.75), (.29, 7.05), (.24, 7.3)], .13, .35)]
FOLDS = [("arm", [(148, t), (180, t + .003), (212, t)], .10, .8) for t in (.452, .465, .478, .491, .504, .517)] + [("arm", [(-48, .490), (0, .497), (52, .489)], .10, .9), ("arm", [(-35, .505), (5, .508), (40, .504)], .08, .6),
         ("leg", [(145, .499), (180, .503), (215, .499)], .12, .9), ("leg", [(150, .512), (180, .515), (210, .512)], .09, .6), ("leg", [(155, .484), (180, .487), (205, .484)], .08, .4),
         ("front", [(1.16, 9.86), (1.27, 10.02), (1.40, 10.14)], .10, .6), ("front", [(1.20, 9.74), (1.32, 9.90), (1.45, 9.98)], .10, .7), ("back", [(1.18, 9.72), (1.30, 9.88), (1.44, 9.98)], .10, .6),
         ("front", [(-.52, 8.03), (0, 8.00), (.5, 8.04)], .10, .55), ("front", [(-.45, 7.53), (0, 7.50), (.45, 7.53)], .10, .5), ("front", [(-.36, 8.44), (0, 8.42), (.36, 8.45)], .08, .3),
         ("trunk", [(88, 8.12), (105, 8.16), (124, 8.24)], .10, .4), ("trunk", [(92, 8.30), (108, 8.34), (126, 8.43)], .09, .3), ("front", [(-.24, 11.03), (0, 10.98), (.24, 11.03)], .08, .5)] \
    + [("leg", [(-34 + 3 * k, t), (0, t - .004 * (1 if t < .49 else -1)), (34 - 3 * k, t)], .10, .75) for k, t in enumerate((.456, .464, .472, .479))] + [("leg", [(-24, t), (0, t + .003), (24, t)], .09, .5) for t in (.524, .533)]


def shared():
    """picture for every body: red = veins, green = wrinkles, blue = moles and freckles (alpha unused)"""
    f = os.path.join(OUT, "cache", "flesh", "skin_%s.png" % hashlib.md5((SRC + repr((VEINS, FOLDS, RECT, ATLAS, 3))).encode()).hexdigest()[:12])
    if not os.path.exists(f):
        c = Canvas.of(mapped(Body("average", feet=False)), .75)
        w = c.P.copy()                                          # nothing runs straight
        c.P = (w + np.stack([noise(w, 2.6 * CM, 40 + k, 2) for k in range(3)], 1) * .42 * CM).astype(np.float32)
        rgb = np.zeros((len(w), 3), np.float32)
        for col, rows in ((0, VEINS), (1, FOLDS)):
            for ch, pts, wide, k in rows:
                for s in (1, -1):
                    if ch in ("front", "back") and pts[0][0] < 0 and s < 0:
                        continue
                    i, d, t = c.lines(c.path(ch, pts, s), .0)
                    if ch in ("arm", "leg"):
                        ok = c.chart[i] == {"arm": 1, "leg": 3}[ch] + (s < 0)
                        i, d, t = i[ok], d[ok], t[ok]
                    rgb[i, col] = np.maximum(rgb[i, col], np.exp(-(d / wide) ** 2) * k * (.45 + .55 * step(noise(w[i], 5 * CM, 77, 2), -.7, .3)) * step(t, 0, .12) * step(t, 1, .88))
        c.P = w
        for gap, r0, r1, n, area, k in ((6.0, .05, .13, 170, "all", .9), (1.6, .03, .06, 1500, "upper arms+chest+back", .45)):
            q = c.area(area)
            rng = np.random.default_rng(3)
            for j in c.scatter(q, gap, n, 5, 26000):
                if area != "all" and (c.P[j, 2] < 9.6 or rng.random() < .4):
                    continue
                r = rng.uniform(r0, r1)
                i = np.nonzero((np.abs(c.P - c.P[j]) < (r + .1) * CM).all(1))[0]
                rgb[i, 2] = np.maximum(rgb[i, 2], k * step(np.linalg.norm(c.P[i] - c.P[j], axis=1) / CM, r + .07, r - .03))
        picture(f, c, rgb)
    return f


def picture(f, c, rgb, a=None, back=(0, 0, 0)):
    """writes values per texel of the canvas as a png"""
    import bpy
    h, w = c.shape
    q = np.ones((h * w, 4), np.float32)
    q[:, :3] = back
    q[:, 3] = 1 if a is None else 0
    q[c.spots, :3] = rgb
    if a is not None:
        q[c.spots, 3] = a
    im = bpy.data.images.new("flesh", w, h, alpha=True, float_buffer=False, is_data=True)
    im.alpha_mode = "CHANNEL_PACKED"
    im.pixels.foreach_set(np.clip(q, 0, 1).ravel())
    im.file_format = "PNG"
    t = f[:-4] + ".tmp%d.png" % os.getpid()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    im.filepath_raw = t
    im.save()
    bpy.data.images.remove(im)
    try:
        os.replace(t, f)
    except OSError:
        pass
    return f


# ================================================================ colour
def lum(c):
    return .3 * c[0] + .6 * c[1] + .1 * c[2]


TAN = dict(shirt=lambda z, y, x, t, l: np.maximum(np.maximum(step(z, 10.50, 10.72), step(x, .1, .3) * step(z - 1.1 * np.abs(y), 9.92, 10.05)), step(t, .42, .47)), vest=lambda z, y, x, t, l: np.maximum(np.maximum(step(t, .05, .09), step(z, 10.75, 10.9)), step(x, 0, .2) * step(z - 1.0 * np.abs(y), 9.75, 9.9)),
           shorts=lambda z, y, x, t, l: np.maximum(step(z, 7.35, 7.5), step(l, .36, .39)), trousers=lambda z, y, x, t, l: step(z, 7.35, 7.5), none=None)


def tones(p, m, c, tan=None, age=.3, dirt=0.0):
    """colour of the parts of the body as factor on the skin colour c (linear): tint - 1; darker joints, breasts, armpits; paler where the sun does not come"""
    P, N = p.at["base"], p.at["up"]
    Q = left(P)
    dark = float(np.clip(1 - lum(c) / .22, 0, 1))
    f = np.ones((len(P), 3))

    def lay(k, col):
        nonlocal f
        f = f * (1 + np.clip(k, 0, 1)[:, None] * (np.asarray(col, float) - 1))

    def spot(ch, a, s, r, h=None):
        q = m.at(ch, np.array([a]), np.array([s]))[0]
        return np.exp(-(np.linalg.norm((Q - q) / (1, 1, (h or r) / r), axis=1) / (r * CM)) ** 2)
    arms = sum(x for k, x in p.w.items() if k[1:] in ("Arm", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand"))
    legs = sum(x for k, x in p.w.items() if k[1:] in ("Leg", "Shin", "Foot", "Toe1"))
    aa, ta = m.coords(Q, "arm")[:2]
    al, tl = m.coords(Q, "leg")[:2]
    ta, tl = np.where(arms > .5, ta / m.len["arm"], 0), np.where(legs > .5, tl / m.len["leg"], -1)
    ends = (1 - step(P[:, 2], 10.9, 11.3)) * (1 - step(ta, .78, .90)) * (1 - step(tl, .80, .90))                 # head, hands and feet keep the plain colour
    joint = (np.array((1.02, .80, .75)) * (1 - dark) + np.array((.72, .68, .68)) * dark)
    lay(.75 * spot("arm", 182, .487, 2.6), joint)
    lay(.55 * spot("arm", -97, .478, 1.8), joint)
    lay(.65 * spot("leg", 0, .492, 4.0), joint)
    lay(.30 * spot("leg", -4, .57, 2.6), joint)
    lay(.55 * spot("arm", -92, .02, 5.0), (.86, .76, .74))
    lay(.35 * spot("arm", 0, .497, 2.4), (.95, .84, .82))
    lay(.5 * spot("leg", 180, .505, 3.2), (.93, .84, .82))
    if m.b.build.get("female", 0) < .5:
        d = np.linalg.norm(Q - m.at("front", np.array([.66]), np.array([9.51]))[0], axis=1) / CM + .12 * noise(P, .6 * CM, 3, 1)
        lay(step(d, 1.42, 1.02) * .9, np.array((.80, .50, .46)) * (1 - dark) + np.array((.50, .42, .42)) * dark)
        lay(step(d, .55, .30) * .5, (.86, .74, .74))
    lay(.6 * spot("front", 0, 7.76, .9), (.66, .52, .50))
    lay(.45 * spot("front", 0, 6.6, 6.5), (.84, .76, .74))
    lay(.4 * step(-N[:, 0], .2, .7) * np.exp(-((P[:, 2] - 6.1) / .25) ** 2), (.84, .74, .72))
    sun = np.clip(.5 * N[:, 2] + .35 * step(P[:, 2], 8.6, 10.4) - .2, -.4, .6) * ends                                   # shoulders and back see more sun than belly and inner arm
    lay(np.maximum(sun, 0), np.array((.93, .84, .80)) * (1 - dark) + np.array((.86, .84, .84)) * dark)
    inner = np.where(ta > 0, step(-np.sin(np.radians(aa)), .2, .9), 0) + np.where(tl > 0, step(-np.sin(np.radians(al)), .3, .9) * .8, 0)
    lay((np.maximum(-sun, 0) + .5 * inner) * ends, (1.07, 1.09, 1.09))
    if tan and tan != "none":
        kind, k = (tan.split() + ["1"])[:2]
        w = TAN[kind](P[:, 2] + .035 * noise(P, .35, 6, 2), P[:, 1], N[:, 0], ta + .006 * noise(P, .3, 8, 2), tl)
        f = f * (1 + ((1 - w) * ends)[:, None] * (1 - .72 * dark) * float(k) * np.array((.17, .32, .42)))
    f = f * (1 + (.045 * noise(P, 1.0, 12, 2) * ends)[:, None] * (1.0, 1.25, 1.3))
    return f - 1, ends, ta, tl


# ---------------------------------------------------------------- materials
def patch(m):
    """a Net to go on with a finished material: net, shader, colour, roughness, normal"""
    n = mat.Net.__new__(mat.Net)
    n.m, n.t, n.memo = m, m.node_tree, {}
    b = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED")
    get = lambda k: b.inputs[k].links[0].from_socket if b.inputs[k].is_linked else (tuple(b.inputs[k].default_value) if hasattr(b.inputs[k].default_value, "__len__") else b.inputs[k].default_value)
    return n, b, get("Base Color"), get("Roughness"), get("Normal") if b.inputs["Normal"].is_linked else None


def tex(n, f, color=False):
    import bpy
    im = bpy.data.images.load(f, check_existing=True)
    im.colorspace_settings.name = "sRGB" if color else "Non-Color"
    im.alpha_mode = "CHANNEL_PACKED"
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.interpolation, t.extension = im, "Cubic", "EXTEND"
    n.t.links.new(n.uv(1.0), t.inputs[0])
    return t


def split_rgb(n, t):
    s = n.t.nodes.new("ShaderNodeSeparateColor")
    n.t.links.new(t.outputs[0], s.inputs[0])
    return s.outputs


def topping(n, b, col, ro, nm, paint=None, relief=None, sweat=0.0, dust="#8f7758", base_coat=.02):
    """what lies on the skin: paint (picture or the attributes pcol, pcov, pdull), dust (attribute dust), sweat (attribute wet)"""
    if paint:
        t = tex(n, paint, True)
        pc, cov = t.outputs[0], t.outputs[1]
        r = split_rgb(n, tex(n, relief))
        dull = r[1]
        nm = n.bump(n.math("MULTIPLY", n.math("SUBTRACT", r[0], .5), .5 * CM), 1.0, 1.0, nm)
    else:
        pc, cov, dull = n.attr("pcol", "Vector"), n.attr("pcov", "Fac"), n.attr("pdull", "Fac")
    rub = n.noise(31, 3, .7, seed=8)
    cov = n.math("MULTIPLY", cov, n.math("SUBTRACT", 1, n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(rub, .48, .66), .38), dull)))      # dry paint sits unevenly in the pores
    col = n.mix(cov, col, pc)
    ro = n.math("ADD", ro, n.math("MULTIPLY", n.math("MULTIPLY", cov, dull), .24), clamp=True)
    du = n.math("MULTIPLY", n.attr("dust", "Fac"), n.ramp(n.noise(6, 5, .7, seed=5), .30, .72, .15, 1), clamp=True)
    col = n.mix(du, col, mat.rgb(dust))
    ro = n.math("ADD", ro, n.math("MULTIPLY", du, .25), clamp=True)
    wet = n.math("MULTIPLY", n.attr("wet", "Fac"), n.ramp(n.noise(3.4, 5, .65, seed=2), .32, .66, .25, 1))
    wet = n.math("MULTIPLY", wet, n.math("SUBTRACT", 1, n.math("MULTIPLY", n.math("MAXIMUM", du, n.math("MULTIPLY", cov, dull)), .8)), clamp=True)
    ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", wet, .20), clamp=True)
    if sweat > .45:                                             # beads
        v = n.voronoi(24, vec=n.rest(1, 3))
        big = n.ramp(n.noise(2.2, 4, .6, seed=6), .45, .62)
        bead = n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(v, .24, .05), big), n.attr("wet", "Fac"))
        nm = n.bump(bead, min(1.0, sweat), .010, nm)
        ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", bead, .3), clamp=True)
        wet = n.math("MAXIMUM", wet, bead)
    for k, v in (("Base Color", col), ("Roughness", ro), ("Coat Weight", n.math("ADD", n.math("MULTIPLY", wet, .55), base_coat, clamp=True))):
        n.set(b.inputs[k], v)
    b.inputs["Coat Roughness"].default_value = .28 - .10 * min(1, sweat)
    if nm is not None:
        n.set(b.inputs["Normal"], nm)
    return n.m


def skin_net(name, c, seed=0, age=.3, veins=.5, folds=.4, freckles=.3, rough=.56, paint=None, relief=None, sweat=.2, dust="#8f7758"):
    """skin of the bare body: near the neck the same as head.skin_material, near hands and feet the same as mat.skin (attribute limb), so that no seam shows"""
    n = mat.Net(name)
    c = mat.rgb(c)
    k = .16
    a, b, d = n.noise(1.7, 4, .6, seed=seed), n.noise(7, 5, .65, seed=seed + 1), n.noise(26, 4, .7, seed=seed + 2)
    col = n.mix(n.ramp(a, .3, .7), mat.shade(c, 1 - .6 * k), (c[0] * (1 + .6 * k), c[1] * (1 + .25 * k), c[2] * (1 + .1 * k)))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .42, .75), .42), col, (c[0] * 1.02, c[1] * .80, c[2] * .74))
    col = n.mix(n.math("MULTIPLY", n.ramp(d, .5, .8), .16), col, mat.shade(c, .74))
    a2, b2 = n.noise(1.6, 4, .6, seed=0), n.noise(16, 4, .7, seed=1)
    co2 = n.mix(n.ramp(a2, .3, .7), mat.shade(c, .9), mat.toward(mat.shade(c, 1.08), (c[0] * 1.15, c[1] * .92, c[2] * .85), .5))
    co2 = n.mix(n.math("MULTIPLY", n.ramp(b2, .52, .78), .22), co2, mat.shade(c, .72))
    limb = n.attr("limb", "Fac")
    col = n.mix(limb, col, co2)
    s = split_rgb(n, tex(n, shared()))
    vein = n.math("MULTIPLY", s[0], veins)
    fold = n.math("MULTIPLY", s[1], folds)
    col = n.mix(n.math("MULTIPLY", vein, .30), col, (c[0] * .70, c[1] * .74, c[2] * .82))
    col = n.mix(n.math("MULTIPLY", fold, .45), col, (c[0] * .58, c[1] * .46, c[2] * .42))
    col = n.mix(n.math("MULTIPLY", s[2], freckles), col, (c[0] * .36, c[1] * .25, c[2] * .20))
    # surface: pores, the fine lozenges of the skin, veins, folds
    pore = n.ramp(n.voronoi(34), 0, .5)
    cell = n.ramp(n.voronoi(15, feature="DISTANCE_TO_EDGE"), 0, .10)
    h = n.math("ADD", n.math("MULTIPLY", pore, .0011), n.math("MULTIPLY", cell, .0004 + .0016 * max(0, age - .25)))
    h = n.math("ADD", h, n.math("MULTIPLY", n.noise(14, 5, .65, seed=seed + 4), .0018))
    if age > .55:                                               # crepe of old skin
        h = n.math("ADD", h, n.math("MULTIPLY", n.noise(1, 3, .6, vec=n.rest((5, 5, 24))), .010 * (age - .5)))
    h = n.math("ADD", h, n.math("SUBTRACT", n.math("MULTIPLY", vein, .085 * CM), n.math("MULTIPLY", fold, .10 * CM)))
    nm = n.bump(h, 1.0, 1.0)
    ro = n.math("ADD", n.math("MULTIPLY", b, .10), rough - .05)
    zone = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.attr("tint"), i1=(1, 1, 1))
    col = n.mix(1.0, col, zone, "MULTIPLY")
    L = lum(c)
    n.finish(col, ro, 0, nm, tint=False, Subsurface_Weight=.30, Subsurface_Radius=(1.0, .36, .18), Subsurface_Scale=.022 + .02 * min(1, L / .3), Specular_IOR_Level=.30 + .10 * min(1, L / .25), Coat_Weight=.02, Coat_Roughness=.28)
    return topping(n, n.shader, col, ro, nm, paint, relief, sweat, dust)


def coated(name, sweat=.2, dust="#8f7758"):
    """a finished skin (hands, feet, head) that also takes paint, dust and sweat"""
    new = "coated %.2f %s %s" % (sweat, dust, name)

    def make(text):
        m = mat.make(name).copy()
        m.name = text
        n, b, col, ro, nm = patch(m)
        return topping(n, b, col, ro, nm, None, None, sweat, dust, b.inputs["Coat Weight"].default_value)
    return mat.define(new, make)


def film(P, N, ta, tl, sweat, dust, face=False):
    """attributes wet and dust for places in the rest pose"""
    z = P[:, 2]
    wet = sweat * np.clip(.55 + .45 * noise(P, .8, 31, 2) + .35 * step(z, 8.6, 10.2) - .35 * step(z, 5.5, 3.0), .1, 1.2)
    du = dust * np.clip(step(z, 4.6, .3) * 1.05 + .25 * noise(P, .7, 33, 3) * step(z, 7.0, 3.0) + np.where(ta > .5, .30 * step(ta, .6, 1.05), 0), 0, 1)
    return np.clip(wet, 0, 1.2), du


# ================================================================ body hair
def fur(p, m, amount=.4, color="#1c1410", grey=0.0, seed=0, where=None):
    """fine hairs on breast, belly, forearms, legs and in the armpits: gives fn(figure) for f.hairs. p: the skin with at base, up, seen"""
    rng = np.random.default_rng(seed + 9)
    T = p.lv.reshape(-1, 3)
    P, N = p.at["base"], p.at["up"]
    Q = left(P)
    arms = sum(x for k, x in p.w.items() if k[1:] in ("Arm", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand"))
    legs = sum(x for k, x in p.w.items() if k[1:] in ("Leg", "Shin", "Foot", "Toe1"))
    aa, ta = m.coords(Q, "arm")[:2]
    al, tl = m.coords(Q, "leg")[:2]
    ta, tl = ta / m.len["arm"], tl / m.len["leg"]
    arm, leg, tr, y, z, fr = step(arms, .45, .6), step(legs, .45, .6), step(1 - arms - legs, .3, .6), Q[:, 1], Q[:, 2], step(N[:, 0], .1, .5)
    g = lambda x, w: np.exp(-(x / w) ** 2)
    A = min(1.0, amount)
    # hairs per square cm and length in cm of the zones
    pit = np.exp(-(np.linalg.norm(Q - m.at("arm", np.array([-92]), np.array([.03]))[0], axis=1) / (3.0 * CM)) ** 2)
    Z = [(tr * fr * step(z, 8.9, 9.4) * step(10.5, z - .0, z - .3) * (g(y, .22 + .25 * A) + .8 * A * g(np.hypot((y - .62) / .42, (z - 9.55) / .38), 1)) * (z < 10.45), 7 * A, 2.3), (tr * fr * g(y, .10 + .20 * A * A) * step(z, 6.7, 6.9) * step(9.3, z, z - .2) * (z < 9.3), 9 * A, 1.9),
         (arm * step(ta, .50, .62) * step(ta, .93, .86) * (.35 + .65 * step(np.cos(np.radians(aa - 75)), -.4, .5)), 6.5 * A, 1.3), (arm * step(ta, .30, .5) * step(ta, .60, .5) * .4, 3 * A, 1.0), (leg * step(tl, .50, .58) * step(tl, .93, .86), 5.5 * A, 1.5),
         (leg * step(tl, .08, .4) * step(tl, .56, .5) * (.4 + .6 * step(np.cos(np.radians(al)), -.5, .6)), 3.2 * A, 1.3), (pit, 30 * min(1, .35 + A), 3.4), (tr * step(-N[:, 0], .3, .7) * step(z, 9.2, 10.2) * max(0, A - .7), 5, 1.4)]
    seen = p.at.get("seen", np.ones(len(P)))
    a, b, c = (p.v[T[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 / CM ** 2
    ok = seen[T].min(1) > .85
    G = []
    for dens, per, L in Z:
        w = dens[T].mean(1) * per * area * ok
        n = rng.poisson(w.sum())
        if n < 3:
            continue
        t = rng.choice(len(T), n, p=w / w.sum())
        u = rng.random((n, 2))
        u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
        B = np.stack([1 - u.sum(1), u[:, 0], u[:, 1]], 1)
        mixed = lambda x: (x[T[t]] * (B[:, :, None] if x.ndim == 2 else B)).sum(1)
        root, nn = mixed(p.v), unit(mixed(N))
        on_arm, on_leg = mixed(arms) > .5, mixed(legs) > .5
        s = np.where(root[:, 1] < 0, -1, 1)
        axis = np.where((mixed(ta) < .5)[:, None], m.ax["arm"][1] - m.ax["arm"][0], m.ax["arm"][2] - m.ax["arm"][1])
        d = np.where(on_arm[:, None], unit(axis) * np.stack([np.ones(n), s, np.ones(n)], 1) + .45 * np.cross(nn, unit(axis)), np.stack([0 * s, np.where(on_leg, 0, -s * .55 * step(np.abs(root[:, 1]), 0, .25)), -np.ones(n)], 1))
        d = d + rng.normal(0, .38, (n, 3))
        d = unit(d - nn * (d * nn).sum(1, keepdims=True))
        ln = L * CM * rng.uniform(.45, 1.15, n) * (.7 + .3 * A)
        lift = rng.uniform(.25, .75, n)
        q = np.linspace(0, 1, 6)
        side = np.cross(nn, d)
        wave = rng.uniform(-1, 1, n)[:, None] * np.sin(q[None] * rng.uniform(2, 5, n)[:, None]) * .16
        pts = root[:, None] - nn[:, None] * .004 + (d[:, None] * q[None, :, None] + nn[:, None] * (lift[:, None] * q[None] * (1 - .62 * q[None]))[..., None] + side[:, None] * wave[..., None]) * ln[:, None, None]
        W = np.stack([mixed(x) for x in p.w.values()], 1)
        G.append((pts, W, ln))
    if not G:
        return None
    pts, W, ln = (np.concatenate(x) for x in zip(*G))
    keys = list(p.w)
    white = rng.random(len(pts)) < grey

    def grow(f):
        import bpy
        from . import hair
        look = hair.colors(color, grey)
        n, k = pts.shape[:2]
        cu = bpy.data.hair_curves.new(f.name + "_fur")
        cu.add_curves([k] * n)
        cu.position_data.foreach_set("vector", pts.astype(np.float32).ravel())
        r = np.array([.75, 1, .95, .8, .55, .2]) * .0058 * CM
        cu.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", np.tile(r, n).astype(np.float32))
        for q in ("hair", "grey"):
            cu.materials.append(mat.make(look[q]))
        cu.attributes.new("material_index", "INT", "CURVE").data.foreach_set("value", white.astype(np.int32))
        ob = bpy.data.objects.new(f.name + "_fur", cu)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = f.arm
        use = [i for i, b in enumerate(keys) if W[:, i].max() > .03 and b in f.names]
        w = W[:, use] / np.maximum(W[:, use].sum(1, keepdims=True), 1e-6)
        for j, i in enumerate(use):
            cu.attributes.new("w_" + keys[i], "FLOAT", "POINT").data.foreach_set("value", np.repeat(w[:, j], k).astype(np.float32))
        hair.follow(ob, f.arm, [keys[i] for i in use])
        f.objects[ob.name] = ob
    grow.count = len(pts)
    return grow


# ================================================================ the finished skin
def pressed(p, layers, deep=.32):
    """how the clothes (parts) meet the skin: at seen (0 hidden .. 1 bare); the relief gives way below cloth and straps"""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    trees = [BVHTree.FromPolygons(l.v.tolist(), [q.tolist() for q in l.faces()]) for l in layers]
    B, U = p.at["base"], p.at["up"]
    gap = np.full(len(B), 9.0)
    for t in trees:
        for i, (q, n) in enumerate(zip(B - U * .05, U)):
            r = t.ray_cast(q, n, deep + .05)[3]
            if r is not None and r - .05 < gap[i]:
                gap[i] = r - .05
    nb = neighbours(p)
    p.at["seen"] = spread(nb, (gap > 5).astype(float), 1)
    over = np.where(gap < 5, np.maximum(p.at["d"] - np.maximum(gap - .012, -.02), 0), 0)
    over = np.maximum(over, spread(nb, over, 3))
    p.v = p.v - U * over[:, None]
    return p


def refine(body, color="#7a4a30", muscle=None, fat=None, age=.3, hair=0, sweat=.2, paint=None, tattoo=None, scars=0, seed=0, tan=None, dust=0.0, dust_color="#8f7758", veins=None, freckles=None,
           hands=True, feet=True, neck=True, rig_name=None, layers=(), tris=60000, hair_color="#1c1410", grey=0.0, head_seed=0):
    """the bare skin of a skin.Body with anatomy, colour, paint: a Part with weights (material and attributes included). See GUIDE_flesh.md. p.fur, when there is hair: put it into f.hairs"""
    c = next((x for x in color.split() if x[0] == "#"), "#7a4a30")
    B = body.build
    fem = B.get("female", 0)
    muscle, fat = B.get("muscle", .6) if muscle is None else muscle, B.get("fat", .25) if fat is None else fat
    m = mapped(body)
    p = form(body, muscle, fat, age, seed % 5, tris)
    p = join_up(p, body, hands, feet, neck, rig_name, fem)
    if layers:
        p = pressed(p, layers)
    todo = works(paint, tattoo, scars)
    lin = mat.rgb(c)
    dark = float(np.clip(1 - lum(lin) / .22, 0, 1))
    tint, ends, ta, tl = tones(p, m, lin, tan, age)
    veins = float(np.clip((.25 + 1.0 * muscle + .5 * age) * (1 - .9 * fat) * (1 - .75 * fem), 0, 1.2)) if veins is None else veins
    folds, freckles = .22 + .75 * age, (.65 * (1 - .55 * dark)) if freckles is None else freckles
    p.at.update(tint=tint, limb=np.maximum(step(ta, .70, .86), step(tl, .74, .88)))
    p.at["wet"], p.at["dust"] = film(p.v, p.at["up"], ta, tl, sweat, dust)
    pics = (None, None)
    if todo:
        key = hashlib.md5(repr((SRC, open(os.path.abspath(__file__), encoding="utf8").read(), body.key, repr(paint), repr(tattoo), scars, seed, c)).encode()).hexdigest()[:16]
        pics = tuple(os.path.join(OUT, "cache", "flesh", "%s_%s.png" % (k, key)) for k in ("paint", "relief"))
        if not all(os.path.exists(x) for x in pics):
            q = Canvas.of(m, 1.0 if tattoo else .75, skin=hexa(c), seed=seed)
            for fn, col, o in todo:
                fn(q, col, **o)
            w = q.cov > .02
            picture(pics[0], q, np.where(w[:, None], q.col, q.col[w].mean(0) if w.any() else 0), q.cov, q.col[w].mean(0) if w.any() else (0, 0, 0))
            picture(pics[1], q, np.stack([.5 + q.high / .5, q.dull, 0 * q.dull], 1), back=(.5, 0, 0))
    p.uv = np.clip(unroll(p, m), 0, 1)
    opt = dict(seed=head_seed, age=round(age, 2), veins=round(veins, 2), folds=round(folds, 2), freckles=round(freckles, 2), paint=pics[0], relief=pics[1], sweat=round(sweat, 2), dust=dust_color)
    name = "flesh %s %s" % (c, hashlib.md5(repr(sorted(opt.items(), key=str)).encode()).hexdigest()[:8])
    mat.define(name, lambda n: skin_net(n, c, **opt))
    p = p.mat(name)
    p.fur = fur(p, m, hair, hair_color, grey, seed) if hair else None
    p.at = {k: x for k, x in p.at.items() if k in ("tint", "limb", "wet", "dust")}
    return p


class Later(Part):
    """the smooth body, for the clothes to be cut on; becomes the finished skin when Soldier.done() gives it the colour of the face"""

    def __init__(self, p, make):
        self.__dict__.update(p.copy().__dict__)
        self.make = make

    def mat(self, name, faces=None):
        return self.make(name)


# usual amount of body hair by people (people.PEOPLE); men of other groups .3
FUR = {"northwest european": .45, "german": .45, "iberian": .6, "italian-austrian": .6, "hungarian": .5, "russian-slavic": .45, "turkish-anatolian": .75, "north african": .55, "omani-swahili": .35, "persian": .8, "north indian": .5, "rajput": .5, "sikh": .6, "pathan": .7, "baluch": .6, "bengali": .3, "maori": .2,
       "anglo-american": .45, "llanero": .35, "brazilian european": .5, "brazilian mixed": .3, "plains native american": .04, "pacific northwest native": .06, "andean": .03, "mapuche": .05, "han chinese": .05, "manchu": .05, "japanese": .1, "korean": .06, "vietnamese": .04, "javanese-malay": .05, "gurkha": .08, "kazakh": .1}


def undress(f, o=None, **kw):
    """the bare parts of a man get real skin. f: a Soldier (any time before done()), or a Figure with o = its Outfit (after the clothes, right before o.dress(f)). Options as in refine(); left out ones follow from the person"""
    lazy = o is None
    o = o if o is not None else f.o
    P = f.__dict__.get("P") or kw.pop("person", None)
    kw.pop("person", None)
    if P is not None:
        fem = P.sex == "f"
        base = dict(age=P.face.get("age", .3), seed=P.seed, head_seed=P.seed % 97, hair_color=P.hair_color, grey=max(0, P.grey - .1), hair=0 if fem else .8 * FUR.get(P.people, .12) * (1 if P.years > 20 else .3), color=P.skin)
        kw = {**base, **kw}
    kw.setdefault("rig_name", f.rig_name)
    sweat, dust, dc = kw.get("sweat", .2), kw.get("dust", 0.0), kw.get("dust_color", "#8f7758")
    todo = works(kw.get("paint"), kw.get("tattoo"), 0)
    body = o.b
    add = f.add

    def make(text):
        k = dict(kw)
        if lazy:                                                # what done() will put on
            k["color"] = text
            feet = f.__dict__.get("_feet")
            hd = f.__dict__.get("_hands") or {}
            k.setdefault("feet", bool(feet) and (feet[0] in (None, "bare") or "sandal" in str(feet[0]) or feet[0] == "waraji"))
            k.setdefault("hands", not hd.get("gloves"))
        p = refine(body, layers=[l["part"] for l in o.layers], **k)
        if p.fur:
            f.hairs.append(p.fur)
        return p

    def more(part, label="body", bone=None):
        """hands, feet and face take the same paint, dust and sweat"""
        kind = {"hands": "hands", "feet": "feet", "shoes": "feet", "face": "face"}.get(label)
        if kind and (todo or dust or sweat > .3):
            skins = [i for i, x in enumerate(part.mats) if x.startswith(("fineskin", "skin", "coated"))]
            if skins:
                part = part.copy()
                q = Canvas.on(part, mapped(body), kind, skin=hexa(next(x for x in (kw.get("color") or "#7a4a30").split() if x[0] == "#")), seed=kw.get("seed", 0))
                for fn, col, a in todo:
                    fn(q, col, **a)
                lin = np.stack([np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4) for x in q.col.T], 1)
                s = q.s if kind != "face" else np.zeros(len(q.P))
                wet, du = film(part.v, q.N, s if kind == "hands" else 0 * s, s if kind == "feet" else 0 * s, sweat, dust)
                part.at.update(pcol=lin, pcov=q.cov.astype(float), pdull=q.dull.astype(float), wet=wet, dust=du)
                part.mats = [coated(x, sweat, dc) if i in skins else x for i, x in enumerate(part.mats)]
        return add(part, label, bone)
    f.add = more
    if lazy:
        o.b.part = Later(body.part, make)
    else:
        o.b.part = make(kw.get("color", "#7a4a30"))
    return f
