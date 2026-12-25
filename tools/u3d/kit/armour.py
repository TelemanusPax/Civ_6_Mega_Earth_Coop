"""Body armour of all cultures, 1450-1900, worn over the clothes of an Outfit (garment.py). See GUIDE_armour.md.
Every set is one call: cuirass(o, "french"), tosei(o, color="#7a1512"), char_aina(o) ... put on after the clothes, before belts and sashes.
How it works: a Form is a smooth stiff shape round trunk, neck, arm or leg, as far out as what is worn there (o.env). Plates are cut on it (slab: real thickness, rounded rim), collected in a
Suit and bound to one bone (or a fixed mix), so that they stay rigid; stamp() puts many copies of a small thing (rivets, scales, buckles, rings) on any surface.
Lengths, widths, thickness in cm; heights as names or units (garment.HEIGHTS); angles 0 front, 90 left (or outer side of a limb), 180 back."""
import functools, math
import numpy as np
from mathutils.bvhtree import BVHTree
from . import mat
from .core import *
from .skin import step
from .drape import Shape, clip, rims
from .garment import Z, lin, thicken

LEATHER, BUFF, STEEL, BRASS = "leather #3a2416 wear=.5", "leather #c9b48a wear=.3", "plate #a3a29e", "brass wear=.4"


def raw(o):
    """the Outfit itself, also when a Soldier is given"""
    return o.__dict__.get("o", o)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def gauss(R, s, axis=0, wrap=False):
    """blur along an axis, s in cells"""
    if s <= 0:
        return R
    n = int(np.ceil(s * 2.6))
    k = np.exp(-.5 * (np.arange(-n, n + 1) / s) ** 2)
    k /= k.sum()
    P = np.moveaxis(np.asarray(R, float), axis, 0)
    m = len(P)
    ix = np.arange(-n, m + n)
    P = P[ix % m if wrap else np.clip(ix, 0, m - 1)]
    return np.moveaxis(sum(k[i] * P[i:i + m] for i in range(2 * n + 1)), 0, axis)


def _cw(t):
    return np.stack([-.5 * t + t * t - .5 * t ** 3, 1 - 2.5 * t * t + 1.5 * t ** 3, .5 * t + 2 * t * t - 1.5 * t ** 3, -.5 * t * t + .5 * t ** 3])


def cub1(T, i):
    """smooth value of the table T (n, ...) at places i"""
    n = len(T)
    i = np.clip(i, 0, n - 1)
    j = np.minimum(i.astype(int), n - 2)
    w = _cw(i - j)
    return sum(w[k].reshape(i.shape + (1,) * (T.ndim - 1)) * T[np.clip(j + k - 1, 0, n - 1)] for k in range(4))


def cub2(R, i, a):
    """smooth value of R (n, m), closed in the second way"""
    n, m = R.shape
    i = np.clip(i, 0, n - 1)
    j = np.minimum(i.astype(int), n - 2)
    b = np.floor(a).astype(int)
    w, u = _cw(i - j), _cw(a - b)
    return sum(w[k] * u[l] * R[np.clip(j + k - 1, 0, n - 1), (b + l - 1) % m] for k in range(4) for l in range(4))


def table(rows, x):
    """smooth curve without overshoot through [(x, y), ...]"""
    t = spline_table(rows, 81)
    return np.interp(x, t[:, 0], t[:, 1])


# ================================================================ forms
class Form:
    """smooth stiff shape round "trunk", "neck", "arm" or "leg", lying gap cm outside of everything worn. at(s, a, lift) -> points, normals.
    s: height z for trunk, neck and leg; share of the arm for "arm" (0 shoulder joint, .49 elbow, 1 wrist, -.25 = towards the neck). soft = (cm, degrees) how stiff it is.
    shape(s, a, R): own changes of the radius R (units). tight: at most so many cm over the skin (plates strapped on over loose cloth; then call press())"""
    NA = 72

    def __init__(self, o, where="trunk", side=1, gap=.3, soft=(3.0, 15), shape=None, lo=None, hi=None, tight=None):
        o = raw(o)
        self.o, self.where, self.side, self.shape, self.gap = o, where, side, shape, gap
        X, m = np.array([1.0, 0, 0]), np.array([1, side, 1.0])
        if where == "trunk":
            s = np.arange(lo or 4.4, (hi or 10.9) + .01, .1)
            xf, xb, _ = o.girth(s)
            C = np.stack([gauss((xf + xb) / 2, 6), 0 * s, s], 1)
            f, u, far, tree = np.tile(X, (len(s), 1)), np.tile([0, 1.0, 0], (len(s), 1)), 4.0, o.core.tree
        elif where == "neck":
            s = np.arange(lo or 10.5, (hi or 11.4) + .01, .05)
            C = np.stack([np.interp(s, [10.5, 10.9, 11.75], [.05, .13, .42]), 0 * s, s], 1)
            f, u, far, tree = np.tile(X, (len(s), 1)), np.tile([0, 1.0, 0], (len(s), 1)), 1.0, o.core.tree
        elif where == "leg":
            s = np.arange(lo or .5, (hi or 6.9) + .01, .1)
            A = np.array(o.leg_axis())[::-1]
            C = np.stack([gauss(np.interp(s, A[:, 2], A[:, k]), 3) for k in (0, 1)] + [s], 1) * m
            f, u, far, tree = np.tile(X, (len(s), 1)), np.tile([0, float(side), 0], (len(s), 1)), 1.5, o.env.tree
        else:
            S, E, H = o.arm_axis()
            l1, l2 = np.linalg.norm(E - S), np.linalg.norm(H - E)
            L = self.L = l1 + l2
            s = np.arange(lo or -.30, (hi or 1.12) + .001, .02)
            t = s * L
            C = np.where(t[:, None] < 0, S + t[:, None] * np.array([.05, 1, -.02]), np.where(t[:, None] < l1, S + t[:, None] * (E - S) / l1, E + (t[:, None] - l1) * (H - E) / l2))
            C = gauss(np.concatenate([C[:1] - (C[1] - C[0]) * np.arange(12, 0, -1)[:, None], C, C[-1:] + (C[-1] - C[-2]) * np.arange(1, 13)[:, None]]), 3.2)[12:-12]
            d = unit(np.gradient(C, axis=0))
            u = unit(np.cross(X, d))
            f = np.cross(d, u)
            C, f, u = C * m, f * m, u * m
            far, tree = 1.1, self._armtree(o)
        self.s, self.C, self.f, self.u = s, C, f, u
        a = np.radians(np.arange(self.NA) * 360 / self.NA)
        D = f[:, None] * np.cos(a)[None, :, None] + u[:, None] * np.sin(a)[None, :, None]

        def cast(tree):
            R = np.full(D.shape[:2], np.nan)
            for i in range(len(s)):
                for j in range(self.NA):
                    r = far
                    if where == "leg" and np.sin(a[j]) < -.05:  # not into the other leg
                        r = min(far, max((abs(C[i, 1]) - .02) / -np.sin(a[j]), .5))
                    h = tree.ray_cast(C[i] + D[i, j] * r, -D[i, j], r)
                    if h[0] is not None:
                        R[i, j] = r - h[3]
            ok = np.isfinite(R)
            rows = np.nonzero(ok.sum(1) > 4)[0]
            ang = np.arange(self.NA)
            for i in range(len(s)):
                k = rows[np.abs(rows - i).argmin()]
                g = np.nonzero(ok[k])[0]
                v = np.interp(ang, np.concatenate([g - self.NA, g, g + self.NA]), np.tile(R[k, g], 3))
                R[i] = np.where(np.isfinite(R[i]), R[i], v)
            if where == "arm":                                  # the armpit side does not count
                q = np.median(R[:, 0:37], axis=1, keepdims=True)
                R[:, 38:] = np.minimum(R[:, 38:], q * 1.15)
            return R
        R = self.env = cast(tree)
        T = R + gap * CM
        if tight is not None:
            self.skin = cast(o.env.trees[0][0])
            T = np.minimum(T, self.skin + tight * CM)
        if where in ("trunk", "neck"):
            T = np.maximum(T, T[:, (-np.arange(self.NA)) % self.NA])
        self.raw = T
        cell = (s[1] - s[0]) * (self.L if where == "arm" else 1) / CM
        sm = lambda x: gauss(gauss(x, soft[0] / cell), soft[1] / 5, 1, True)
        Q = T
        for _ in range(7):
            Q = sm(np.maximum(Q, T))
        miss = np.maximum(T - Q, 0)
        for _ in range(2):
            miss = np.maximum.reduce([miss, np.roll(miss, 1, 1), np.roll(miss, -1, 1), np.vstack([miss[:1], miss[:-1]]), np.vstack([miss[1:], miss[-1:]])])
        self.R = Q + gauss(gauss(miss, 1.2), 1.2, 1, True)

    def where_is(self, P):
        """s, a and distance from the axis for points near the form"""
        P = np.asarray(P, float)
        s = self.o.along(self.o.left(P), self.o.arm_axis())[0] if self.where == "arm" else P[:, 2]
        i = (s - self.s[0]) / (self.s[1] - self.s[0])
        q = P - cub1(self.C, i)
        x, y = (q * cub1(self.f, i)).sum(1), (q * cub1(self.u, i)).sum(1)
        return s, np.degrees(np.arctan2(y, x)), np.hypot(x, y)

    @staticmethod
    def _armtree(o):
        e = o.env
        if getattr(e, "armtree", None) is None:
            q = []
            for p in e.layers:
                c = p.centers()
                m = (o.b.arm(c) > .4) | ((c[:, 2] > 10.0) & (np.abs(c[:, 1]) > .45))
                if m.any():
                    q.append(p.keep(m))
            p = join(q)
            t, _ = p.tris()
            e.armtree = BVHTree.FromPolygons(p.v.tolist(), p.lv[t].tolist())
        return e.armtree

    def pos(self, S, A, lift=0.0):
        i = (S - self.s[0]) / (self.s[1] - self.s[0])
        R = cub2(self.R, i, A * self.NA / 360)
        if self.shape:
            R = self.shape(S, (A + 180) % 360 - 180, R)
        a = np.radians(A)[..., None]
        return cub1(self.C, i), (cub1(self.f, i) * np.cos(a) + cub1(self.u, i) * np.sin(a)) * (R + lift)[..., None]

    def at(self, S, A, lift=0.0):
        """points and normals; lift in cm"""
        S, A, lift = np.broadcast_arrays(np.asarray(S, float), np.asarray(A, float), np.asarray(lift, float) * CM)
        C, D = self.pos(S, A)
        h = .02 if self.where == "arm" else .04
        g = lambda s, a: sum(self.pos(s, a))
        n = unit(np.cross(g(S, A + 2) - g(S, A - 2), g(S + h, A) - g(S - h, A)))
        n = n * np.sign((n * D).sum(-1, keepdims=True))
        return C + D + n * lift[..., None], n

    def radius(self, s, a):
        return np.linalg.norm(self.pos(np.asarray(s, float), np.asarray(a, float))[1], axis=-1)

    def deg(self, width, s, a=90):
        """degrees that a width in cm takes at height s"""
        return np.degrees(width * CM / self.radius(s, a))


def press(o, F, s0, s1, soft=3.5, margin=.12):
    """squeezes the cloth worn so far below a tight form F on an arm or leg between s0 and s1, so that it swells out beside the plates and does not come through. Call it before the plates are made"""
    o = raw(o)
    if not hasattr(F, "skin"):
        return
    e = soft * CM / (F.L if F.where == "arm" else 1)

    def shift(V):
        on = (V[:, 1] * F.side > .05) & ((o.b.arm(V) > .3) if F.where == "arm" else ((V[:, 2] < 6.7) & (o.b.arm(V) < .5)))
        ix = np.nonzero(on)[0]
        s, a, r = F.where_is(V[ix])
        m = (s > s0 - e) & (s < s1 + e)
        ix, s, a, r = ix[m], s[m], a[m], r[m]
        if not len(ix):
            return V
        i, j = (s - F.s[0]) / (F.s[1] - F.s[0]), a * F.NA / 360
        k = step(s, s0 - e, s0) * (1 - step(s, s1, s1 + e))
        skin, env, new = cub2(F.skin, i, j), cub2(F.env, i, j), cub2(F.R, i, j) - (margin + F.gap * .5) * CM
        f = np.clip((new - skin) / np.maximum(env - skin, .01), .05, 1)
        t = np.where(r > skin, skin + (r - skin) * (f * k + 1 - k), r)
        i0 = cub1(F.C, i)
        q = V[ix] - i0
        V = V.copy()
        V[ix] = i0 + q * (t / np.maximum(r, 1e-6))[:, None]
        return V
    for l in o.layers:
        l["part"].v = shift(l["part"].v)
        c = l["cloth"]
        if c is not None:
            c.part.v = shift(c.part.v)
            c._t = c.kd = None
    L = [o.env.layers[0]]
    for p in o.env.layers[1:]:
        q = p.copy()
        q.v = shift(q.v)
        L.append(q)
    o.env = Shape(L)
    o._core = None
    o._measure()


def rings_uv(o, c, size=None):
    """measures the pattern of a trunk garment along its real girth, so that mail rings and quilting are not squeezed on the breast"""
    o = raw(o)
    l = next(l for l in o.layers if l["cloth"] is c)
    p = l["part"]
    A = np.arange(-180, 181, 6)
    B = around(o, c, A, np.full(len(A), 9.0))
    r = np.linalg.norm((B - [[float(c.axes["mid"](np.array([9.0]))[0]), 0, 9.0]])[:, :2], axis=1)
    ok = np.isfinite(r) & ((np.abs(A) < 60) | (np.abs(A) > 125))
    r = np.interp(A, A[ok], r[ok])
    P = np.stack([r * np.cos(np.radians(A)), r * np.sin(np.radians(A))], 1)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    uv = o.unroll(p, c.axes)
    cen = np.add.reduceat(p.at["base"][p.lv], p.fs[:-1]) / np.diff(p.fs)[:, None]
    arm = np.repeat(o.is_arm(cen) if c.axes.get("arm") is not None else np.zeros(len(cen), bool), np.diff(p.fs))
    d = np.degrees(uv[:, 0] / c.axes["R"]) + 180
    turn = np.floor(d / 360)
    u = turn * arc[-1] + np.interp(d - turn * 360, A + 180, arc)
    p.uv = np.stack([np.where(arm, uv[:, 0] / .5 * .66, u), uv[:, 1]], 1)


class Yoke:
    """like Form, for what lies on the shoulders round the neck: at(r, a) with r = distance from the neck's middle (units, .5 .. 1.6), seen from above"""

    def __init__(self, o, gap=.3, soft=(2.0, 12), shape=None, x=.12, lo=.45, hi=1.75):
        o = raw(o)
        self.o, self.x = o, x
        self.r = np.arange(lo, hi + .01, .05)
        a = np.radians(np.arange(72) * 5)
        tree = o.env.tree
        H = np.full((len(self.r), 72), np.nan)
        for i, r in enumerate(self.r):
            for j, b in enumerate(a):
                h = tree.ray_cast((x + r * np.cos(b), r * np.sin(b), 12.5), (0, 0, -1), 6)
                if h[0] is not None and h[0][2] < 11.25:
                    H[i, j] = h[0][2]
        for j in range(72):
            ok = np.isfinite(H[:, j])
            H[:, j] = np.interp(self.r, self.r[ok], H[ok, j]) if ok.any() else 10.6
        for i in range(1, len(self.r)):                         # falls outwards, at most steeply
            H[i] = np.clip(H[i], H[i - 1] - .16, H[i - 1] + .01)
        T = np.maximum(H, H[:, (-np.arange(72)) % 72]) + gap * CM
        Q = T
        for _ in range(5):
            Q = gauss(gauss(np.maximum(Q, T), soft[0] / .673), soft[1] / 5, 1, True)
        self.H = np.maximum(Q, T - .02) if shape is None else shape(Q)

    def pos(self, S, A):
        z = cub2(self.H, (S - self.r[0]) / .05, A / 5)
        a = np.radians(A)
        return np.stack([self.x + S * np.cos(a), S * np.sin(a), z], -1)

    def at(self, S, A, lift=0.0):
        S, A, lift = np.broadcast_arrays(np.asarray(S, float), np.asarray(A, float), np.asarray(lift, float) * CM)
        n = unit(np.cross(self.pos(S + .03, A) - self.pos(S - .03, A), self.pos(S, A + 2) - self.pos(S, A - 2)))
        return self.pos(S, A) + n * lift[..., None], n


# ================================================================ meshes
def slab(P, N, t=.2, m=STEEL, wrap=False, soft=.3, back=True, uv=None):
    """plate of thickness t (cm) on a grid of points P (rows, columns, 3) with outward normals N; rounded rim, crisp edge"""
    t = t * CM
    Q = np.concatenate([P, N], 2)

    def pad(Q):
        f = lambda a, b: min(.4, 1.3 * t / max(np.linalg.norm(a[..., :3] - b[..., :3], axis=-1).mean(), 1e-6))
        a, b = f(Q[0], Q[1]), f(Q[-1], Q[-2])
        return np.concatenate([Q[:1], Q[:1] + (Q[1:2] - Q[:1]) * a, Q[1:-1], Q[-1:] + (Q[-2:-1] - Q[-1:]) * b, Q[-1:]])
    Q = pad(Q)
    if not wrap:
        Q = pad(Q.transpose(1, 0, 2)).transpose(1, 0, 2)
    P, N = Q[..., :3], unit(Q[..., 3:])
    r, c = P.shape[:2]
    H = np.full((r, c), t)
    H[0] = H[-1] = t * (1 - soft)
    if not wrap:
        H[:, 0] = H[:, -1] = t * (1 - soft)
    O = P + N * H[..., None]
    ids = np.arange(r * c).reshape(r, c)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(r - 1), np.arange(c if wrap else c - 1), indexing="ij"))
    j2 = (j + 1) % c
    F = np.stack([ids[i, j], ids[i, j2], ids[i + 1, j2], ids[i + 1, j]], 1)
    W = np.concatenate([P, P[:, :1]], 1) if wrap else P
    U = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(W, axis=1), axis=2).mean(0))])
    Vv = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))])
    if uv is not None:
        U, Vv = U + uv[0], Vv + uv[1]
    T = np.stack([np.stack([U[j], Vv[i]], 1), np.stack([U[j + 1], Vv[i]], 1), np.stack([U[j + 1], Vv[i + 1]], 1), np.stack([U[j], Vv[i + 1]], 1)], 1)
    f0 = F[len(F) // 2]
    o = O.reshape(-1, 3)
    turn = np.dot(np.cross(o[f0[1]] - o[f0[0]], o[f0[3]] - o[f0[0]]), N.reshape(-1, 3)[f0[0]]) < 0
    loops = [ids[0], ids[-1][::-1]] if wrap else [np.concatenate([ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2:0:-1, 0]])]
    V, Fs, Ts, base = [o], [F], [T], r * c
    inner = base
    if back:
        V.append(P.reshape(-1, 3))
        Fs.append(F[:, ::-1] + inner), Ts.append(T[:, ::-1])
        base += r * c
    cen = P.reshape(-1, 3)
    for k, l in enumerate(loops):
        B, n = cen[l], N.reshape(-1, 3)[l]
        e = unit(np.cross(np.roll(B, -1, 0) - np.roll(B, 1, 0), n))
        ref = B - (cen[ids[1] if k == 0 else ids[-2][::-1]] if wrap else B.mean(0))
        e = e * np.sign((e * ref).sum())
        q = len(l)
        a, b = np.arange(q), (np.arange(q) + 1) % q
        rows = [l, base + a] + ([l + inner] if back else [])
        V.append(B + n * t * .35 + e * t * .4)
        base += q
        for x, y in zip(rows[:-1], rows[1:]):
            Fs.append(np.stack([x[b], x[a], y[a], y[b]], 1))
            w = np.linalg.norm(B[b] - B[a], axis=1)
            s = np.cumsum(w)
            Ts.append(np.stack([np.stack([s, 0 * s], 1), np.stack([s - w, 0 * s], 1), np.stack([s - w, 0 * s + .02], 1), np.stack([s, 0 * s + .02], 1)], 1))
    F, T = np.concatenate(Fs), np.concatenate(Ts)
    if turn:
        F, T = F[:, ::-1], T[:, ::-1]
    return Part(np.concatenate(V), F, uv=T.reshape(-1, 2), mat=know(m))


def stamp(q, P, N, up=(0, 0, 1), size=1.0, w=None):
    """copies of the small part q (x right, y up, z out; in cm) at points P with normals N; up: direction(s) of its y axis. w: weights per place {bone: (n,)}, every copy stays rigid"""
    P, N = np.asarray(P, float).reshape(-1, 3), unit(np.asarray(N, float).reshape(-1, 3))
    n, k = len(P), len(q.v)
    if not n:
        return Part(np.zeros((0, 3)), lv=[], fs=[0])
    U = np.broadcast_to(np.asarray(up, float), P.shape)
    U = U - N * (U * N).sum(1, keepdims=True)
    bad = np.linalg.norm(U, axis=1) < .05
    if bad.any():
        U = U.copy()
        U[bad] = np.array([1.0, 0, 0]) - N[bad] * N[bad][:, :1]
    U = unit(U)
    X = np.cross(U, N)
    v = q.v[None] * np.broadcast_to(np.asarray(size, float).reshape(-1, 1, 1), (n, 1, 1)) * CM
    V = P[:, None] + v[..., :1] * X[:, None] + v[..., 1:2] * U[:, None] + v[..., 2:] * N[:, None]
    lv = (q.lv[None] + np.arange(n)[:, None] * k).ravel()
    fs = np.concatenate([[0], (q.fs[1:][None] + np.arange(n)[:, None] * len(q.lv)).ravel()])
    p = Part(V.reshape(-1, 3), lv=lv, fs=fs, uv=np.tile(q.uv * CM, (n, 1)), mi=np.tile(q.mi, n), mats=q.mats, smooth=np.tile(q.sm, n))
    if w:
        p.w = {b: np.repeat(np.broadcast_to(x, (n,)), k) for b, x in w.items()}
    return p


def dome(r=.45, h=.6, m=BRASS, seg=8, flat=False):
    """rivet or stud for stamp(); h = height as share of r"""
    pr = [(r, 0), (r * .97, h * r * .35), (r * .62, h * r * .86), (0, h * r)] if not flat else [(r, 0), (r, h * r * .7), (r * .8, h * r), (0, h * r)]
    t = np.arange(seg) * 2 * np.pi / seg
    V = np.concatenate([np.stack([np.cos(t) * a, np.sin(t) * a, 0 * t + z], 1) for a, z in pr[:-1]] + [np.array([[0, 0, pr[-1][1]]])])
    k = len(pr) - 1
    F = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(k - 1) for j in range(seg)]
    F += [((k - 1) * seg + j, (k - 1) * seg + (j + 1) % seg, k * seg) for j in range(seg)]
    p = Part(V, F, mat=know(m))
    p.uv = p.v[p.lv][:, :2]
    return p


def rosette(r=1.2, m=BRASS, petals=8):
    """flower-shaped rivet head"""
    t = np.linspace(0, 2 * np.pi, petals * 4, endpoint=False)
    R = r * (.82 + .18 * np.abs(np.cos(t * petals / 2)))
    rows = [np.stack([np.cos(t) * R * k, np.sin(t) * R * k, 0 * t + z * r], 1) for k, z in ((1, 0), (.98, .10), (.72, .20), (.42, .13), (.36, .34), (.02, .42))]
    p = grid(np.array(rows), wrap=True, mat=know(m))
    return p if p.normals()[-1, 2] > 0 else p.flip()


def buckle(w=3.2, h=3.6, m=BRASS, r=.22, prong=True):
    """frame with tongue for stamp(); the strap (width w) runs along y"""
    a, b = w / 2 + .35, h / 2
    L = [(-a, -b), (a, -b), (a, b), (-a, b)]
    Q = path([(x * k, y * j, r) for (x, y) in L for k, j in ((1, .72), (.80, 1)) for _ in (0,)][:0] or [(-a, -b * .8, r), (-a * .85, -b, r), (a * .85, -b, r), (a, -b * .8, r), (a, b * .8, r), (a * .85, b, r), (-a * .85, b, r), (-a, b * .8, r)], 28, True)
    p = tube(Q, r, 6, know(m), closed=True)
    if prong:
        p = p + tube([(0, -b * 1.05, r * 1.9), (0, 0, r * 2.4), (0, b * 1.1, r * 1.9)], r * .62, 6, m) + tube([(-a, 0, r), (a, 0, r)], r * .7, 6, m)
    return p


def roll(P, N, r=.35, m=STEEL, rope=0.0, closed=False, off=0.0, seg=None):
    """rolled edge along a line (r cm); rope = distance of the notches in cm (roped edge)"""
    P, N = np.asarray(P, float), np.asarray(N, float)
    seg = seg or (8 if r > .3 or rope else 5)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM
    n = max(5, int(L / (rope / 5 if rope else 1.7)))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([P, P[:1]]) if closed else P, axis=0), axis=1))])
    x = np.linspace(0, s[-1], n, endpoint=not closed)
    g = lambda A: np.stack([np.interp(x, s, (np.concatenate([A, A[:1]]) if closed else A)[:, k]) for k in range(3)], 1)
    P, N = g(P), unit(g(N))
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0))
    O = unit(np.cross(T, N))
    a = np.arange(seg) * 2 * np.pi / seg
    R = np.full((n, seg), r * CM)
    if rope:
        R *= 1 - .30 * (.5 + .5 * np.cos(2 * np.pi * x[:, None] / CM / rope + a[None])) ** 4
    V = P[:, None] + N[:, None] * (off * CM + r * CM * .35) + O[:, None] * (np.cos(a) * R)[..., None] + N[:, None] * (np.sin(a) * R)[..., None]
    p = grid(V, wrap=True, wrap_rows=closed, mat=know(m), caps=not closed)
    from .garment import volume
    return p if volume(p) > 0 else p.flip()


def ribbon(P, N, width=2, t=.2, m=LEATHER, closed=False, lift=0.0, taper=None, n=None):
    """flat strap or trim (cm) along a line with given normals"""
    P, N = np.asarray(P, float), unit(np.asarray(N, float))
    if n:
        k = np.linspace(0, len(P) - 1, n)
        g = lambda A: np.stack([np.interp(k, np.arange(len(A)), A[:, j]) for j in range(3)], 1)
        P, N = g(P), unit(g(N))
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0))
    S = unit(np.cross(N, T))
    w = width * CM / 2 * (np.ones(len(P)) if taper is None else np.interp(np.linspace(0, 1, len(P)), *zip(*taper)))
    u = np.linspace(-1, 1, 3)
    G = P[None] + S[None] * (u[:, None] * w[None])[..., None] + N[None] * lift * CM
    if closed:
        return slab(G, np.repeat(N[None], 3, 0), t, m, wrap=True)
    return slab(G, np.repeat(N[None], 3, 0), t, m)


def tile(w=4, h=6, t=.15, m=STEEL, shape="square", bulge=.3, seg=5, rows=4, tip=.5):
    """one scale or small plate for stamp(), hanging down from the origin (top middle). shape: square, round (lower end), point, leaf, both (round at both ends), fish"""
    v = np.linspace(0, 1, rows + (3 if shape != "square" else 0))
    x = np.clip((v - (1 - tip)) / tip, 0, 1)
    k = dict(square=lambda: 0 * v + 1, round=lambda: np.sqrt(np.clip(1 - x * x * .97, 0, 1)), point=lambda: 1 - x * .93, leaf=lambda: 1 - x ** 1.7 * .94, fish=lambda: np.sqrt(np.clip(1 - x ** 2.4 * .97, 0, 1)),
             both=lambda: np.sqrt(np.clip(1 - (np.abs(v - .5) * 2) ** 4 * .8, 0, 1)))[shape]()
    u = np.linspace(-1, 1, seg)
    P = np.stack([u[None] * w / 2 * k[:, None], np.repeat(-v[:, None] * h, seg, 1), bulge * (1 - u[None] ** 2) * k[:, None] + 0 * v[:, None]], 2)
    N = unit(np.stack([np.repeat(2 * bulge * u[None] / max(w / 2, .1), len(v), 0), 0 * P[..., 0], 1 + 0 * P[..., 0]], 2))
    p = slab(P * CM, N, t, m)
    p.v, p.uv = p.v / CM, p.uv / CM
    return p


def emblem(form, fn, s, a, size=10, lift=.05, t=.06, m="gold wear=.5", n=36, w=None, turn=0.0):
    """flat figure on a form (or anything with at(s, a, lift)): fn(x, y) < 0 inside, x to the man's left, y up, both about -1..1; size = full height in cm"""
    u = np.linspace(-1.05, 1.05, n)
    x, y = np.meshgrid(u, u)
    r = np.radians(turn)
    h = size * CM / 2
    S, A = s + y * h, a + np.degrees(x * h / form.radius(np.asarray(s, float), np.asarray(a, float)))
    P, N = form.at(S, A, lift)
    p = grid(P, mat=know(m))
    if (p.normals() * N.reshape(-1, 3)).sum() < 0:
        p = p.flip()
    p = clip(p, fn(x * np.cos(r) + y * np.sin(r), y * np.cos(r) - x * np.sin(r)).ravel())
    return thicken(p, t * CM, 0)


# figures for emblem()
def _disc(x, y, cx=0.0, cy=0.0, r=1.0):
    return np.hypot(x - cx, y - cy) - r


FIGURES = dict(disc=lambda x, y: _disc(x, y), ring=lambda x, y: np.abs(_disc(x, y, r=.84)) - .15, diamond=lambda x, y: np.abs(x) + np.abs(y) * 1.0 - 1,
               takeda=lambda x, y: np.minimum.reduce([np.abs(x - i) * .62 + np.abs(y - j) - .43 for i, j in ((0, .5), (0, -.5), (.74, 0), (-.74, 0))]),
               bar=lambda x, y: np.maximum(np.abs(x) - 1, np.abs(y) - .16), bars=lambda x, y: np.maximum(np.abs(x) - .95, np.minimum.reduce([np.abs(y - j) - .14 for j in (-.55, 0, .55)])),
               stars=lambda x, y: np.minimum.reduce([_disc(x, y, 0, 0, .30)] + [_disc(x, y, .66 * np.sin(k * np.pi / 3), .66 * np.cos(k * np.pi / 3), .27) for k in range(6)]),
               well=lambda x, y: np.minimum.reduce([np.maximum(np.abs(x + .38 + s_) - .13, np.abs(y) - .95) for s_ in (0, -.76)] + [np.maximum(np.abs(y + .38 + s_) - .13, np.abs(x) - .95) for s_ in (0, -.76)]),
               cross=lambda x, y: np.minimum(np.maximum(np.abs(x) - .2, np.abs(y) - .95), np.maximum(np.abs(y) - .2, np.abs(x) - .95)),
               sun=lambda x, y: np.hypot(x, y) - (.42 + .56 * np.abs(np.cos(np.arctan2(y, x) * 8)) ** 3), circle_bar=lambda x, y: np.minimum(np.abs(_disc(x, y, r=.84)) - .13, np.maximum(np.abs(y) - .13, np.abs(x) - .8)),
               crescent=lambda x, y: np.maximum(_disc(x, y, 0, 0, .95), .78 - np.hypot(x, y - .30)), shield=lambda x, y: np.maximum(np.abs(x) - .8 * np.sqrt(np.clip(1 - np.clip(-y - .1, 0, 1) ** 2 * 1.2, 0, 1)), np.abs(y) - .92))


# ================================================================ a suit under construction
class Plate:
    """a plate of a suit: P (rows from bottom to top, columns, 3) = its outer face, N normals. at(u, v) with u, v 0..1"""

    def __init__(self, suit, P, N, t, w, wrap, m):
        self.suit, self.P, self.N, self.t, self.w, self.wrap, self.m = suit, P + N * t * CM, N, t, w, wrap, m

    def at(self, u, v, lift=0.0):
        r, c = self.P.shape[:2]
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        a, b = np.clip(v, 0, 1) * (r - 1), np.clip(u, 0, 1) * (c - 1)
        i, j = np.minimum(a.astype(int), r - 2), np.minimum(b.astype(int), c - 2)
        f, g = (a - i)[..., None], (b - j)[..., None]
        q = lambda T: (T[i, j] * (1 - g) + T[i, j + 1] * g) * (1 - f) + (T[i + 1, j] * (1 - g) + T[i + 1, j + 1] * g) * f
        n = unit(q(self.N))
        return q(self.P) + n * lift * CM, n

    def line(self, edge="top", inset=0.0, a=0.0, b=1.0, n=60, lift=0.0):
        """points and normals along an edge (bottom top left right), inset cm inside it, from share a to b"""
        P, N = (self.P, self.N) if edge in ("top", "bottom") else (self.P.transpose(1, 0, 2), self.N.transpose(1, 0, 2))
        if edge in ("top", "right"):
            P, N = P[::-1], N[::-1]
        d = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)])
        g = lambda T, j: np.array([np.interp(inset * CM, d[:, j], T[:, j, k]) for k in range(3)])
        Q, M = np.array([g(P, j) for j in range(P.shape[1])]), np.array([g(N, j) for j in range(P.shape[1])])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        x = np.linspace(a, b, n) * s[-1]
        f = lambda A: np.stack([np.interp(x, s, A[:, k]) for k in range(3)], 1)
        return f(Q) + unit(f(M)) * lift * CM, unit(f(M))

    def length(self, edge="top"):
        """length of an edge in cm"""
        P = self.line(edge, 0, n=20)[0]
        return np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM

    def dots(self, edge="top", inset=1.2, step_=3.0, a=0.0, b=1.0, head=None, r=.35, m=BRASS, h=.6, up=None):
        """rivets along an edge"""
        P, N = self.line(edge, inset, a, b, 90)
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM
        k = max(2, int(round(L / step_)) + 1)
        i = np.linspace(0, 89, k).round().astype(int)
        return self.suit.stamp(head or dome(r, h, m), P[i], N[i], w=self.w)

    def spots(self, uv, head=None, r=.4, m=BRASS, h=.6, lift=0.0, **kw):
        """rivets or other small parts at [(u, v), ...]"""
        q = np.asarray(uv, float).reshape(-1, 2)
        P, N = self.at(q[:, 0], q[:, 1], lift)
        return self.suit.stamp(head or dome(r, h, m), P, N, w=self.w, **kw)

    def roll(self, edge="top", r=.35, rope=0.0, a=0.0, b=1.0, m=None, off=0.0):
        P, N = self.line(edge, 0, a, b, 60)
        return self.suit.add(roll(P - N * self.t * .6 * CM, N, r, m or self.m, rope, off=off), self.w)

    def border(self, edge="top", width=1.2, inset=.1, a=0.0, b=1.0, m=BRASS, t=.08, n=None):
        """flat strip along an edge"""
        n = n or max(5, int(self.length(edge) / 1.8))
        P, N = self.line(edge, inset + width / 2, a, b, n)
        return self.suit.add(ribbon(P, N, width, t, m), self.w)

    def lining(self, edge="top", out=1.2, m="broadcloth #8f1d22", trim="wool #e9e4d6", wave=.18, a=0.0, b=1.0, step_=2.6, t=.25):
        """padded cloth edge that shows beyond the rim, slightly wavy"""
        n = max(8, int(self.length(edge) * (b - a) / (step_ / 5 if wave > .06 else 1.8)))
        P, N = self.line(edge, 0, a, b, n)
        Q, _ = self.line(edge, 1.5, a, b, n)
        O = unit(P - Q)
        O = unit(O - N * (O * N).sum(1, keepdims=True) * .6)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) / CM
        z = wave * np.sin(s * 2 * np.pi / step_)
        U = P - N * (self.t + t * .5) * CM
        k = [(-1.2, 0), (0, .0), (out * .5, .12), (out, .25)]
        G = np.stack([U + O * x * CM + N * ((h + z * max(x, 0) / out) * CM)[:, None] for x, h in k])
        M = np.repeat(N[None], 4, 0)
        self.suit.add(slab(G, M, t, m), self.w)
        if trim:
            R = G[-1] + N * t * .5 * CM
            self.suit.add(tube(R, .20 * CM, 5, know(trim), caps=True), self.w)


class Suit:
    """collects the parts of one armour; done() puts it on the outfit as one layer. w: weights = bone name, {bone: share} or fn(points) -> {bone: values}"""

    def __init__(self, o, label="armour", w="Ribcage"):
        self.o, self.label, self.w, self.parts, self.outer, self.plates, self.forms = raw(o), label, w, [], [], {}, {}

    def weigh(self, p, w=None, each=False):
        w = self.w if w is None else w
        if callable(w):
            c = p.v
            W = w(c)
            p.w = {b: np.broadcast_to(np.asarray(x, float), (len(c),)).copy() for b, x in W.items()}
            return p
        return p.skin(w)

    def add(self, p, w=None):
        if p is not None and len(p.v):
            self.parts.append(self.weigh(p, w))
        return p

    def slab(self, P, N, t=.2, m=STEEL, w=None, name=None, wrap=False, grow=True, back=True, soft=.3, uv=None):
        w = self.w if w is None else w
        self.add(slab(P, N, t, m, wrap, soft, back, uv), w)
        if grow:
            g = grid(P + N * t * CM, wrap=wrap)
            g = g if (g.normals() * N.reshape(-1, 3)).sum() > 0 else g.flip()
            self.outer.append(self.weigh(g, w))
        q = Plate(self, P, N, t, w, wrap, m)
        if name:
            self.plates[name] = q
        return q

    def rigid(self, P, w=None):
        """one fixed mix of bones for a whole piece: the mean over its points"""
        w = self.w if w is None else w
        if not callable(w):
            return w
        W = {b: float(np.mean(x)) for b, x in w(np.asarray(P, float).reshape(-1, 3)).items()}
        t = sum(W.values())
        return {b: x / t for b, x in W.items() if x / t > .02}

    def stamp(self, q, P, N, up=(0, 0, 1), size=1.0, w=None):
        w = self.w if w is None else w
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P):
            return None
        W = w(P) if callable(w) else w if isinstance(w, dict) else {w: 1.0}
        p = stamp(q, P, N, up, size, {b: np.broadcast_to(np.asarray(x, float), (len(P),)) for b, x in W.items()})
        self.parts.append(p)
        return p

    def done(self, cover=True, grow=True):
        self.part = join(self.parts)
        self.o.layer(self.part, self.label, None, cover, grow=join(self.outer) if grow and self.outer else False)
        return self


# ---------------------------------------------------------------- weights
def trunk_w(o, stiff=.55, lo=8.0, hi=10.2):
    """weights for stiff things on the trunk: smoothly from pelvis to ribs, stiff = share that is the same everywhere"""
    p = o.b.part
    m = (np.abs(p.v[:, 1]) < .7) & (p.v[:, 2] > 5.8) & (p.v[:, 2] < 10.6)
    z = np.arange(5.8, 10.7, .2)
    T = {}
    for b in ("Pelvis", "Spine1", "Ribcage"):
        x = p.w.get(b, np.zeros(len(p.v)))[m]
        T[b] = np.array([x[np.abs(p.v[m, 2] - q) < .2].mean() for q in z])
    s = np.maximum(sum(T.values()), 1e-6)
    T = {b: gauss(x / s, 1.5) for b, x in T.items()}
    g = (z >= lo) & (z <= hi)
    mean = {b: x[g].mean() for b, x in T.items()}

    def w(P):
        return {b: np.interp(P[..., 2], z, x) * (1 - stiff) + mean[b] * stiff for b, x in T.items()}
    return w


def hang_w(o, top=7.6, low=5.2, follow=.8, side=None):
    """weights for what hangs from the waist: pelvis at the top, more and more the thighs below"""
    def w(P):
        P = np.asarray(P, float)
        k = follow * step(P[..., 2], top, low)
        l = step(P[..., 1], -.45, .45) if side is None else np.full(P.shape[:-1], float(side > 0))
        up = step(P[..., 2], 7.2, 8.6) * .8
        return dict(Pelvis=(1 - k) * (1 - up), Spine1=(1 - k) * up, LLeg=k * l, RLeg=k * (1 - l))
    return w


def arm_w(o, side=1):
    """weights for stiff things on the arm by share of the arm (see Form "arm"): shoulder, upper arm, forearm"""
    n = "L" if side > 0 else "R"
    A = o.arm_axis()

    def w(P):
        t = o.along(o.left(np.asarray(P, float).reshape(-1, 3)), A)[0]
        a, f = step(t, -.12, .14), step(t, .44, .54)
        g = step(t, .60, .98)
        return {n + "Shoulder": 1 - a, n + "Arm": a * (1 - f), n + "Forearm": f * (1 - g * .7), n + "ForearmTwist01": f * g * .3, n + "ForearmTwist02": f * g * .4}
    return w


def leg_w(o, side=1):
    n = "L" if side > 0 else "R"
    return lambda P: {n + "Leg": step(P[..., 2], 3.65, 4.05), n + "Shin": 1 - step(P[..., 2], 3.65, 4.05)}


# ================================================================ materials: "plate" "mail" "lacing" "urushi" "inlay" ... registered by know()
def m_plate(name, c="#a3a29e", rough=.25, wear=.4, dirt=.2, scratch=.5, hammer=.4, rust=.12, seed=0, dark=None, **kw):
    """armourer's steel: long scratches, hammer waves, stains; blackened when c is dark"""
    n = mat.Net(name)
    c = mat.rgb(c)
    big, mid, fine = n.noise(.9, 5, .6, seed=seed), n.noise(4.2, 6, .7, dist=.5, seed=seed + 1), n.noise(26, 4, .7, seed=seed + 2)
    dk = mat.rgb(dark) if dark else mat.shade(c, .45)
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .42, .75), .5), c, dk)
    col = n.mix(n.math("MULTIPLY", n.ramp(big, .35, .7), .25), col, mat.shade(c, .7))
    L = None
    for k, r in enumerate(((.3, .2, .9), (1.2, .6, .1), (.2, 1.1, 2.2))):
        v = n.put("ShaderNodeMapping", Vector=n.attr("rest"), Rotation=r, Scale=(1.1, 34, 34), Location=(seed * 3.1 + k, k * 5.0, seed))
        x = n.ramp(n.noise(1.0, 2, .5, vec=v, dist=.15), .655, .70)
        x = n.math("MULTIPLY", x, n.ramp(n.noise(1.3, 3, .6, seed=seed + 20 + k), .45, .62))
        L = x if L is None else n.math("MAXIMUM", L, x)
    lite = mat.toward(mat.shade(c, 1.6), (.75, .75, .75), .35)
    col = n.mix(n.math("MULTIPLY", L, .55 * scratch), col, lite)
    if rust:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.7, 7, .75, seed=seed + 9), .60, .76), rust * 1.6, clamp=True), col, mat.rgb("#6b4128"))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .6), col, mat.shade(dk, .4))
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .05, .45), wear), col, lite)
    ro = n.math("ADD", n.math("ADD", rough - .12, n.math("MULTIPLY", mid, .26)), n.math("MULTIPLY", n.ramp(big, .45, .7), .10), clamp=True)
    ro = n.math("ADD", ro, n.math("MULTIPLY", L, .12 * scratch), clamp=True)
    nm = n.bump(fine, .05, .01)
    nm = n.bump(L, .25 * scratch, .006, nm)
    if hammer:
        nm = n.bump(n.noise(2.1, 2, .4, seed=seed + 4), .22 * hammer, .10, nm)
    return n.finish(col, ro, 1.0, nm, Specular_IOR_Level=.5)


def m_lacing(name, c="#8f1d1a", w=.55, c2=None, every=0.0, rough=.62, seed=0, **kw):
    """silk cords side by side (kebiki odoshi) along v; w: width of a cord in cm. c2: every n-th cord in this colour"""
    n = mat.Net(name)
    c = mat.rgb(c)
    u = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1 / (w * CM)))
    v = n.put("ShaderNodeSeparateXYZ", None, 1, Vector=n.uv(1 / (w * CM)))
    f = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", u), .5))              # 0 middle .. .5 edge
    h = n.math("SQRT", n.math("SUBTRACT", 1.02, n.math("MULTIPLY", n.math("MULTIPLY", f, f), 4)))
    b = n.math("SINE", n.math("MULTIPLY", n.math("ADD", v, n.math("MULTIPLY", f, 1.6)), 9.0))
    col = n.mix(n.ramp(n.noise(1.2, 4, .6, seed=seed), .3, .7), mat.shade(c, .78), mat.shade(c, 1.15))
    if c2:
        k = n.math("LESS_THAN", n.math("MODULO", n.math("ADD", n.math("FLOOR", u), 400), every or 4), .5)
        col = n.mix(k, col, mat.rgb(c2))
    col = n.mix(n.ramp(h, .62, .10), col, mat.shade(c, .16))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .1, -.8), .35), col, mat.shade(c, .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.4, 6, .7, seed=seed + 2), .52, .8), .3), col, mat.rgb("#6b5a45"))
    nm = n.bump(n.math("ADD", h, n.math("MULTIPLY", b, .10)), .9, w * CM * .5)
    return n.finish(col, rough, 0, nm, Sheen_Weight=.25, Sheen_Roughness=.4, Specular_IOR_Level=.4)


def m_urushi(name, c="#17110f", rough=.22, wear=.4, coat=.7, under="#5a3a24", dirt=.2, seed=0, **kw):
    """lacquer over iron or hide: deep gloss, worn through at the edges, hair cracks, dust"""
    n = mat.Net(name)
    c = mat.rgb(c)
    a, b = n.noise(1.4, 5, .6, seed=seed), n.noise(7, 6, .75, seed=seed + 3)
    col = n.mix(n.ramp(a, .3, .7), mat.shade(c, .75), mat.shade(c, 1.2))
    e = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .08, .4), n.ramp(b, .35, .6))
    col = n.mix(n.math("MULTIPLY", e, wear), col, mat.rgb(under))
    chip = n.math("MULTIPLY", n.ramp(n.noise(5.2, 8, .8, seed=seed + 5), .66, .70), wear)
    col = n.mix(chip, col, mat.rgb(under))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .4), .6), col, mat.shade(c, .3))
    col = mat.grime(n, col, dirt, seed)
    ro = n.math("ADD", rough, n.math("ADD", n.math("MULTIPLY", n.ramp(b, .45, .75), .18), n.math("MULTIPLY", chip, .4)), clamp=True)
    return n.finish(col, ro, 0, n.bump(n.noise(3.0, 3, .5, seed=seed), .10, .05, n.bump(chip, -.4, .01)), Coat_Weight=coat, Coat_Roughness=.12, Specular_IOR_Level=.5)


OWN = dict(plate=m_plate, lacing=m_lacing, urushi=m_urushi)


def know(text):
    """registers a material text of this module (plate lacing urushi) or of headgear.py (mail inlay cloth ...) and returns it"""
    k = text.split()[0]
    if text in mat.DEFINED:
        return text
    if k not in OWN:
        if k not in mat.KINDS:
            from . import headgear
            headgear.know(text)
        return text
    c, kw = [x for x in text.split()[1:] if x[0] == "#"], {}
    for x in text.split()[1:]:
        if "=" in x:
            a, v = x.split("=", 1)
            try:
                v = float(v)
            except ValueError:
                pass
            kw[a] = v

    def build(nm):
        old = bpy.data.materials.get(nm)                        # empty stand-in left by a modifier call of core.py
        if old:
            old.name = "old"
        m = OWN[k](nm, **({"c": c[0]} if c else {}), **kw)
        if old:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    mat.define(text, build)
    return text


# ================================================================ Europe
CUIRASS = dict(
    # drop: cm the front point hangs below the waist; belly: peascod bulge; ridge: middle ridge; flange: turned-out waist edge; puff: how far the chest stands off
    french=dict(m="plate #b4b4b2 rough=.2 hammer=.25 rust=0", neck=10.48, shoulder=10.62, waist=8.0, drop=2.0, ridge=.5, puff=1.6, roll=.0, rivets=(3.0, .42, BRASS), lining=("broadcloth #8f1d22", "wool #e9e4d6"), straps="scales", belt=(4.0, "leather #2a1a12"), rim=(1.3, None)),
    austrian=dict(m="plate #26272a rough=.36 wear=.25 scratch=.3 rust=0", neck=10.46, shoulder=10.6, waist=8.0, drop=2.6, ridge=.6, puff=1.6, back=False, rivets=(3.6, .42, BRASS), lining=("broadcloth #8f1d22", None), straps="cross", border=(.9, BRASS), belt=None),
    prussian=dict(m="plate #c0bfba rough=.17 hammer=.2 rust=0", neck=10.48, shoulder=10.62, waist=7.98, drop=2.2, ridge=.35, puff=1.8, border=(1.1, BRASS), rivets=(3.2, .36, BRASS), lining=("broadcloth #8f1d22", None), straps="scales", belt=(4.2, "leather #e6e0d2")),
    russian=dict(m="plate #1f2022 rough=.3 wear=.25 scratch=.3 rust=0", neck=10.48, shoulder=10.62, waist=7.98, drop=2.0, ridge=.35, puff=1.8, cord=("wool #a3201f", .32), rivets=(3.4, .36, BRASS), straps="scales", belt=(4.2, "leather #1c1714")),
    brass=dict(m="plate #c39a4c rough=.22 hammer=.25 rust=0 dark=#5b3d18", neck=10.48, shoulder=10.62, waist=8.0, drop=2.0, ridge=.4, puff=1.7, rivets=(3.2, .4, "steel wear=.4"), lining=("broadcloth #8f1d22", "wool #e9e4d6"), straps="scales", belt=(4.0, "leather #2a1a12")),
    pikeman=dict(m="plate #8f8d88 rough=.3 rust=.25", neck=10.42, shoulder=10.6, waist=8.12, drop=3.0, ridge=1.0, puff=1.2, flange=1.0, roll=.38, rivets=(5.5, .38, None), straps="plated", belt=(3.2, LEATHER), tassets=dict(lames=6, length=30, a=(2, 84), broad=True)),
    harquebusier=dict(m="plate #85837f rough=.3 rust=.2", neck=10.42, shoulder=10.58, waist=8.02, drop=2.6, ridge=.9, puff=1.3, flange=.7, roll=.38, rivets=(6, .38, None), straps="plated", belt=(3.4, LEATHER), dent=(9.35, 24, 2.4)),
    peascod=dict(m="plate #9c9a95 rough=.26 rust=.12", neck=10.44, shoulder=10.6, waist=8.18, drop=7.5, belly=6.0, ridge=1.1, puff=.8, flange=.6, roll=.5, rope=1.3, rivets=(4.5, .36, BRASS), straps="leather", belt=None, fauld=2, tassets=dict(lames=5, length=20, a=(8, 80))),
    almain=dict(m="plate #8c8a86 rough=.3 rust=.2", neck=10.40, shoulder=10.58, waist=8.15, drop=1.0, belly=2.2, ridge=.2, puff=3.0, flange=.6, roll=.55, rope=1.4, rivets=(5, .36, None), straps="leather", belt=(3.0, LEATHER), fauld=3, tassets=dict(lames=5, length=22, a=(6, 78))),
)
CUIRASS["brandenburg"] = {**CUIRASS["pikeman"], "m": "plate #232323 rough=.42 wear=.35 scratch=.35 rust=.05", "tassets": dict(lames=7, length=30, a=(2, 84), broad=True), "rivets": (5, .38, BRASS)}
CUIRASS["jamestown"] = {**CUIRASS["pikeman"], "drop": 4.5, "belly": 2.0, "rope": 1.3, "tassets": dict(lames=5, length=22, a=(4, 82), broad=True)}


def cuirass(o, style="french", back=None, w=None, label="cuirass", form=None, **over):
    """breast and back plate. style: see CUIRASS (french austrian prussian russian brass pikeman brandenburg harquebusier jamestown peascod almain); every value there can be overridden:
    m = material, neck/shoulder = height of the neck line in the middle / at its corners, waist, drop, belly, ridge, puff, flange, roll (cm), rope, rivets=(step, r, material), border=(width, material),
    lining=(cloth, edge), straps = scales plated leather cross None, belt=(width, material), fauld = lames, tassets = dict for tassets(), dent=(z, angle, size), back = back plate too. -> Suit with plates front, back"""
    d = {**dict(back=True, belly=0, ridge=0, puff=1, flange=0, roll=0, rope=0, lining=None, border=None, belt=None, straps="leather", fauld=0, tassets=None, dent=None, drop=0, cord=None, gap=.5, side=88, arm=48, rivets=None, t=.28, rim=None, badge=None), **CUIRASS[style], **over}
    if back is not None:
        d["back"] = back
    zw, zn, zs = Z(d["waist"]), Z(d["neck"]), Z(d["shoulder"])
    S = Suit(o, label, w or trunk_w(o, .6))
    dn = d["dent"]

    def shape(z, a, R):
        c = np.cos(np.radians(a))
        f = np.clip(c, 0, 1)
        k = R + d["puff"] * CM * np.exp(-((z - 9.45) / .62) ** 2) * (f ** 1.4 + .35 * np.clip(-c, 0, 1))
        if d["belly"]:
            x = np.clip((z - (zw - d["drop"] * CM)) / 1.5, 0, 1)
            k = k + d["belly"] * CM * f ** 3 * np.where(z < zw - d["drop"] * CM, 1, (1 - x) ** .9 * (1 + 1.4 * x))
        k = k + d["ridge"] * CM * np.clip(1 - np.abs(a) / 34, 0, 1) ** 1.6 * step(z, 10.6, 9.6)
        if dn:
            r = np.hypot((z - dn[0]) / CM, np.radians(a - dn[1]) * R / CM) / dn[2]
            k = k - .55 * CM * np.exp(-r ** 2 * 2.2) + .12 * CM * np.exp(-((r - 1.05) / .25) ** 2)
        return k
    F = form or Form(o, "trunk", gap=d["gap"], soft=(3.4, 17), shape=shape)
    S.forms["trunk"] = F
    r, c = 34, 45
    v = np.linspace(0, 1, r)
    u = np.linspace(-1, 1, c)
    zp = 9.05
    q = (zp - zw) / (zn - zw)

    def plate(name, mid, lift, zn, zs, drop, side, arm):
        A = table([(0, side), (q * .72, side), (q, side - 5), (q + .13, side - 21), (q + .30, arm + 6), (.90, arm), (1, arm + 1)], v)
        zb = zw - drop * CM * np.clip(1 - np.abs(u), 0, 1) ** 1.25
        zt = zn + (zs - zn) * np.abs(u) ** 2.2
        ZZ = zb[None] + (zt - zb)[None] * v[:, None]
        L = np.full((r, c), float(lift))
        if d["flange"]:
            L += d["flange"] * np.clip(1 - (ZZ - zb[None]) / (1.6 * CM), 0, 1) ** 1.7
        if d["rim"]:                                            # a line pressed into the metal along the edge
            pass
        P, N = F.at(ZZ, mid + u[None] * A[:, None], L)
        return S.slab(P, N, d["t"], d["m"], name=name)
    B = []
    if d["back"]:
        B.append(plate("back", 180, 0, zn + .12, zs + .02, d["drop"] * .25, d["side"] + 1, d["arm"] - 3))
    B.append(plate("front", 0, d["t"] + .1, zn, zs, d["drop"], d["side"], d["arm"]))
    arm = q * .80
    for p in B:
        if d["lining"]:
            for e, a, b in (("top", 0, 1), ("left", arm, 1), ("right", arm, 1), ("bottom", 0, 1)):
                p.lining(e, .9 if e != "bottom" else 1.3, d["lining"][0], d["lining"][1], a=a, b=b)
        if d["roll"]:
            for e, a in (("top", 0), ("left", arm), ("right", arm)):
                p.roll(e, d["roll"], d["rope"], a=a)
            if d["flange"]:
                p.roll("bottom", d["roll"] * .6)
        else:
            for e in ("top", "left", "right", "bottom"):
                p.roll(e, .16)
        if d["border"]:
            for e, a in (("top", 0), ("left", 0), ("right", 0), ("bottom", 0)):
                p.border(e, d["border"][0], .15, a=a, m=d["border"][1])
        if d["cord"]:
            for e, a in (("top", 0), ("left", 0), ("right", 0), ("bottom", 0)):
                P, N = p.line(e, -.05, a, 1)
                S.add(tube(P, d["cord"][1] * CM, 7, d["cord"][0]))
        if d["rivets"]:
            st, rr, mm = d["rivets"]
            for e, a, b in (("top", .04, .96), ("left", .02, .97), ("right", .02, .97), ("bottom", .03, .97)):
                p.dots(e, 1.35 if not d["roll"] else 1.7, st, a, b, r=rr, m=mm or d["m"])
    S.done()
    if d["straps"]:
        shoulder_straps(o, S, d["straps"])
    if d["belt"]:
        waist_strap(o, S, *d["belt"], z=zw + .22)
    if d["fauld"]:
        fauld(o, d["fauld"], zw - .02, m=d["m"], drop=d["drop"], belly=d["belly"])
    if d["tassets"]:
        tassets(o, m=d["m"], z=zw - .02 - d["fauld"] * 2.6 * CM * .8, **d["tassets"])
    return S


def scales_on(S, P, N, width=4.4, m=BRASS, step_=1.15, w=None):
    """row of overlapping rounded scales along a strap (points, normals from o.lay), as on shoulder straps"""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) / CM
    x = np.arange(.3, s[-1], step_)
    g = lambda A: np.stack([np.interp(x, s, A[:, k]) for k in range(3)], 1)
    Q, M, T = g(P), unit(g(N)), g(np.gradient(P, axis=0))
    M = unit(M - unit(T) * .16)
    S.stamp(tile(width, step_ * 1.9, .10, m, "fish", bulge=.45, seg=7, rows=2, tip=.75), Q + M * .1 * CM, M, up=-unit(T), w=w)


def shoulder_straps(o, S, kind="scales", width=4.4, m=None, leather=LEATHER, metal=BRASS, y=.78):
    """straps from the back plate over the shoulders to the front plate of a cuirass (or between any two plates named front and back)"""
    f, b = S.plates["front"], S.plates.get("back")
    G = Suit(o, S.label + "_straps", S.w)
    for s in (1, -1):
        u = .5 + s * .40
        p1, _ = f.at(u, .80 if kind != "leather" else .90, .3)
        p2 = f.at(u, .93, .3)[0]
        if b is not None:
            q1, q2 = b.at(1 - u, .88, .3)[0], b.at(1 - u, .97, .3)[0]
        else:
            q1, q2 = [np.array(o.spot(180 - s * 28, z)[0]) for z in (9.8, 10.2)]
        top = o.core.near([[.02, y * s, 11.1]])[0][0]
        part, P, N = o.lay([q1, q2, top, p2, p1], width * (.8 if kind == "leather" else .92), leather, thick=.35, lift=.1, label=S.label + "_straps", tight=16)
        w = lambda V, part=part: o._from(_As(part), V)
        G_w = lambda V: o_weights(o, V)
        if kind == "scales":
            scales_on(G, P, N, width, m or metal, w=G_w)
            e = P[-1:], N[-1:]
            G.stamp(tile(width * 1.05, 4.2, .16, m or metal, "both", bulge=.3, seg=7), P[-1:] + (P[-5:-4] - P[-1:]) * .4 + N[-1:] * .12, N[-1:], w=G_w)
            G.stamp(dome(.5, .9, m or metal, 10), f.at([u - .025, u + .025], [.80, .80], .3)[0], np.repeat(N[-1:], 2, 0), w=G_w)
        elif kind == "plated":
            k = np.linspace(len(P) * .30, len(P) - 4, 7).astype(int)
            T = np.gradient(P, axis=0)
            G.stamp(tile(width * .86, 2.4, .13, f.m, "square", bulge=.12, seg=4, rows=2), P[k] + N[k] * .02, N[k], up=-T[k], w=G_w)
            G.stamp(dome(.26, .7, f.m, 6), np.concatenate([P[k] + N[k] * .2 * CM + unit(T[k]) * 1.2 * CM]), N[k], w=G_w)
            G.stamp(buckle(width * .92, 3.4, "iron wear=.5"), P[-3:-2] + N[-3:-2] * .1 * CM, N[-3:-2], up=T[-3:-2], w=G_w)
        else:
            T = np.gradient(P, axis=0)
            G.stamp(buckle(width * .8, 3.0, metal), P[-6:-5] + N[-6:-5] * .1 * CM, N[-6:-5], up=T[-6:-5], w=G_w)
            G.stamp(dome(.4, .6, metal), P[[-2, 2]] + N[[-2, 2]] * .1 * CM, N[[-2, 2]], w=G_w)
        if kind == "cross":                                     # Austrian: no back plate, crossed white straps
            pass
    G.done(cover=False, grow=False)


class _As:
    """lets Outfit._from() read weights from any part"""

    def __init__(self, part):
        self.part, self.kd = part, None


def o_weights(o, V):
    """weights of the outermost things worn at places V (for stamps)"""
    t, W = o._wtree(), o.env.part.w
    i = np.array([t.find(q)[1] for q in np.asarray(V, float).reshape(-1, 3)], int)
    return {b: x[i] for b, x in W.items() if x[i].max() > .01}


def waist_strap(o, S, width=4, m=LEATHER, z=None, metal=BRASS, a=0):
    """belt of a cuirass with buckle in front"""
    part, P, N = o.belt(z or 8.2, width, m, label=S.label + "_belt", thick=.3)
    i = np.argmin(np.abs((o.angle(P) - a + 180) % 360 - 180))
    G = Suit(o, S.label + "_belt", lambda V: o_weights(o, V))
    T = np.gradient(P, axis=0)
    G.stamp(buckle(width, width * 1.05, metal, .24), P[i:i + 1] + N[i:i + 1] * .06 * CM, N[i:i + 1], up=T[i:i + 1])
    G.done(False, False)
    return part


def fauld(o, n=2, z=8.1, m=STEEL, height=2.6, a=92, drop=0.0, belly=0.0, flare=.32, label="fauld", w=None):
    """hoops below the breast plate"""
    S = Suit(o, label, w or hang_w(o, follow=.25))
    dr = lambda A, k: drop * CM * (.92 - k * .16) * np.clip(1 - np.abs(A) / a, 0, 1) ** 1.25
    F = Form(o, "trunk", gap=.7, soft=(3.4, 18), shape=lambda s, A, R: R + np.clip(z - s, -.2, 2) * flare + belly * CM * np.clip(np.cos(np.radians(A)), 0, 1) ** 3 * np.clip(1 - np.abs(z - drop * CM * .7 - s) / 1.0, 0, 1))
    A = np.linspace(-a, a, 41)
    for k in range(n):
        t, b = z - k * height * CM * .8, z - (k * .8 + 1) * height * CM
        v = np.linspace(0, 1, 5)[:, None]
        P, N = F.at(b - dr(A, k + 1)[None] + (t - b + dr(A, k + 1) - dr(A, k))[None] * v, A[None], .55 - k * .16)
        p = S.slab(P, N, .18, m, w=S.rigid(P), name="hoop%d" % k)
        p.dots("top", 1.0, 11, .06, .94, r=.36, m=m)
        p.roll("bottom", .16)
    return S.done()


def tassets(o, lames=5, length=24, a=(5, 80), z=7.95, m=STEEL, broad=False, flare=.22, sides=(1, -1), rivet=None, label="tassets", w=None, back=False, straps=True):
    """thigh plates hanging from the breast plate, each of overlapping lames. a = angles from the middle to the side; length cm; broad: the wide ones of 17th century pikemen; to the knee: length=52, lames=13"""
    z = Z(z)
    F = Form(o, "trunk", gap=.8, soft=(5, 22), shape=lambda s, A, R: R + np.clip(z - s, 0, 1.2) * flare + np.clip(z - s - 1.2, 0, 4) * flare * .4, lo=3.6)
    S = Suit(o, label)
    lh = length / lames
    for sd in sides:
        W = w or hang_w(o, side=sd)
        for k in range(lames):
            t, b = z - k * lh * CM, z - (k + 1.28 if k < lames - 1 else k + 1) * lh * CM
            u = np.linspace(0, 1, 19)
            wide = 1 + (.05 if broad else .0) * k
            aa = (a[0] + (a[1] * wide - a[0]) * u) * sd
            v = np.linspace(0, 1, 5)[:, None]
            low = (.0 if k < lames - 1 else 1) * 2.2 * CM * np.abs(2 * u - 1) ** 5
            s = b + low + (t - b - low) * v
            bow = (1 - (2 * u - 1) ** 2) * (1.0 if broad else 1.3)
            P, N = F.at(s, aa[None], .95 - k * .10 + bow[None] - .35 + .22 * (1 - v))
            p = S.slab(P, N, .17, m, w=S.rigid(P, W), name="%s%d" % ("L" if sd > 0 else "R", k))
            p.roll("bottom", .14 if k < lames - 1 else .28)
            q = [(x, .86) for x in ((.05, .28, .5, .72, .95) if broad else (.07, .5, .93))]
            p.spots(q, r=.36, m=rivet or m)
            if k == 0 and straps:                               # hinges or leather straps that hold it
                for x in (.25, .75):
                    P1, N1 = p.at(x, .75, .1)
                    S.add(ribbon(np.stack([P1, p.at(x, 1, .3)[0], p.at(x, 1, .4)[0] + (0, 0, 2.2 * CM)]), np.stack([N1] * 3), 2.4, .22, LEATHER if not broad else m, n=6), S.rigid(P, W))
                    S.stamp(buckle(2.4, 2.4, rivet or BRASS, .16) if not broad else dome(.45, .6, rivet or m), (P1 + N1 * .2 * CM)[None], N1[None], w=S.rigid(P, W))
    return S.done()


def gorget(o, m=STEEL, r=(.60, 1.22), front=1.35, height=4.5, roll_=.35, rope=0.0, collar=True, lames=2, label="gorget", w=None, rivet=BRASS, t=.2):
    """steel collar with a plate over the upper breast and shoulders (worn over or under the breast plate). r = inner and outer reach (units), front: reach in front"""
    S = Suit(o, label, w or {"Ribcage": .8, "Neck": .2})
    Y = Yoke(o, gap=.35)
    a = np.linspace(-180, 180, 57)[:-1]
    out = r[1] + (front - r[1]) * np.clip(np.cos(np.radians(a)), 0, 1) ** 2
    v = np.linspace(0, 1, 9)[:, None]
    P, N = Y.at(out[None] + (r[0] - out[None]) * v, a[None], .1)
    p = S.slab(P, N, t, m, wrap=True, name="yoke")
    p.roll("bottom", roll_ * .7, rope)
    p.dots("bottom", 1.4, 4.5, r=.32, m=rivet)
    if collar:
        F = Form(o, "neck", gap=.7, soft=(2, 20))
        for k in range(lames):
            h = height / lames
            z0 = 10.78 + (k * h - .8) * CM
            zz = z0 + (h * 1.15 + .4) * CM * np.linspace(0, 1, 4)[:, None] - .10 * np.cos(np.radians(a))[None] * (1.4 - k * .2)
            P, N = F.at(zz, a[None], .25 - .15 * k)
            q = S.slab(P, N, t, m, wrap=True, w={"Ribcage": .55 - .2 * k, "Neck": .45 + .2 * k}, name="collar%d" % k)
        q.roll("top", roll_, rope)
    return S.done()


def pauldrons(o, m=STEEL, lames=5, t=(-.16, .30), a=(-18, 200), roll_=.25, rope=0.0, rivet=None, sides=(1, -1), gap=.8, label="pauldrons", big=1.0):
    """shoulder defences of overlapping lames from near the neck to the middle of the upper arm"""
    S = Suit(o, label)
    for sd in sides:
        F = Form(o, "arm", sd, gap=gap, soft=(3.5, 20))
        W = arm_w(o, sd)
        T = np.linspace(t[0], t[1], lames + 1)
        for k in list(range(lames))[::-1]:
            x = np.linspace(0, 1, 5)[:, None]
            w = np.sin(np.pi * np.clip((k + .8) / lames, 0, 1)) * 14 * big
            A = np.linspace(a[0] - w, a[1] + w, 27)
            s = T[k] - (.0 if k == 0 else .0) + (T[k + 1] - T[k]) * x * 1.35
            P, N = F.at(s, A[None], .75 - .11 * k + .2 * x)
            p = S.slab(P, N, .16, m, w=S.rigid(P, W), name="%s%d" % ("L" if sd > 0 else "R", k))
            p.roll("top", .14 if k < lames - 1 else roll_, rope if k == lames - 1 else 0)
            if k == 0:
                p.roll("bottom", roll_, rope)
            p.spots([(.08, .3), (.5, .3), (.92, .3)], r=.34, m=rivet or m)
    return S.done()


def vambraces(o, m=STEEL, upper=True, elbow=True, lower=True, roll_=.25, sides=(1, -1), gap=.6, rivet=None, label="vambraces", cuff=.96):
    """closed arm plates: upper cannon, elbow cop with wing, lower cannon to the wrist"""
    S = Suit(o, label)
    a = np.linspace(0, 360, 29)[:-1]
    for sd in sides:
        n = "L" if sd > 0 else "R"
        F = Form(o, "arm", sd, gap=gap, soft=(4, 25))
        if upper:
            P, N = F.at(np.linspace(.24, .43, 7)[:, None], a[None])
            S.slab(P, N, .16, m, w=n + "Arm", wrap=True).roll("top", .15)
        if lower:
            s = np.linspace(.57, cuff, 11)[:, None]
            P, N = F.at(s, a[None], .9 * step(s, .85, cuff) + .3 * step(s, .66, .57))
            p = S.slab(P, N, .16, m, w={n + "Forearm": .5, n + "ForearmTwist01": .3, n + "ForearmTwist02": .2}, wrap=True, name=n + "lower")
            p.roll("top", roll_)
            p.spots([(x, y) for x in (.20, .30) for y in (.15, .85)], r=.34, m=rivet or m)
        if elbow:
            for k, (x0, x1, l) in enumerate(((.40, .47, .25), (.52, .60, .25), (.445, .55, .55))):
                A = np.linspace(58 if k < 2 else 40, 318 if k < 2 else 312, 25)
                x = np.linspace(0, 1, 7)[:, None]
                cop = (.9 * np.sin(np.pi * x) * np.exp(-((A[None] - 195) / 55) ** 2)) if k == 2 else 0
                P, N = F.at(x0 + (x1 - x0) * x, A[None], l + cop)
                p = S.slab(P, N, .16, m, w={n + "Arm": .5, n + "Forearm": .5} if k == 2 else n + ("Arm" if k == 0 else "Forearm"))
                p.roll("top", .13), p.roll("bottom", .13)
            p.spots([(.06, .5), (.94, .5)], r=.45, m=rivet or BRASS)
    return S.done()


# ================================================================ mail
MAIL = "chainmail #96938e size=.85"


def m_chain(name, c="#96938e", size=.85, rough=.34, rust=.15, dirt=.25, seed=0, **kw):
    """riveted rings, every ring a little different; size: distance of the rings in cm"""
    from . import headgear as hg
    n = mat.Net(name)
    c = mat.rgb(c)
    H, M_ = hg.mail_tile()
    sz = (size, size)
    h = hg.tex(n, hg.picture("hg_mail_z", np.clip((H + .35) / .8, 0, 1)), sz, True)
    m = hg.tex(n, hg.picture("hg_mail_m", M_), sz, True)
    cell = n.put("ShaderNodeVectorMath", {"operation": "FLOOR"}, Vector=n.uv((2 / (size * CM), 2 / (size * CM))))
    rnd = n.put("ShaderNodeTexWhiteNoise", {"noise_dimensions": "2D"}, Vector=cell)
    col = n.mix(rnd, mat.shade(c, .62), mat.shade(c, 1.22))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.6, 6, .7, seed=seed), .56, .80), rust * 2.2, clamp=True), col, mat.rgb("#5a4030"))
    col = n.mix(n.math("MULTIPLY", n.ramp(h, .70, .25), .7), col, (.03, .027, .024))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, (.03, .027, .024))
    col = n.mix(m, (.020, .017, .015), col)
    ro = n.math("ADD", n.math("SUBTRACT", 1, n.math("MULTIPLY", m, 1 - rough)), n.math("MULTIPLY", rnd, .14), clamp=True)
    return n.finish(col, ro, n.math("MULTIPLY", m, .92), n.bump(h, 1.0, .060 * size))


OWN["chainmail"] = m_chain


def rings(o, c, edge="hem", m=None, size=.85, rows=2, seed=0, ragged=1.0, label=None):
    """real rings hanging from an edge of a mail garment c, so that its border looks linked and torn, not cut. ragged 0..2"""
    o = raw(o)
    rng = np.random.default_rng(seed)
    r = size * .52
    q = tube(np.concatenate([ring(7, r), np.zeros((7, 1))], 1), .105 * size / .72, 3, know(m or c.part.mats[0]), closed=True, caps=False)
    S = Suit(o, label or c.label + "_rings")
    for B, N, closed in c.edges(edge, n=size * CM, base=True):
        T = np.roll(B, -1, 0) - np.roll(B, 1, 0) if closed else np.gradient(B, axis=0)
        I = unit(np.cross(o._shell_normals(c, B), T))
        P, M = c.at(B, c.thick * .6)
        P2 = c.at(B + I * .5 * CM, c.thick * .6)[0]
        O = unit(P - P2)
        tooth = np.abs(((np.arange(len(B)) / 14.0) % 1) * 2 - 1)
        for k in range(rows):
            keep = rng.random(len(B)) < (1 if k == 0 else np.clip(1.25 - tooth * ragged * k * .9, .1, 1))
            side_ = unit(np.gradient(P, axis=0)) * (size * .5 * CM * (k % 2))
            V = P + O * (k * size * .52 - .1) * CM + side_ + M * rng.normal(0, .03, (len(B), 1)) * CM
            tilt = unit(M + unit(T) * (.45 if k % 2 else -.45) + rng.normal(0, .12, M.shape))
            S.stamp(q, V[keep], tilt[keep], w=lambda X: o._from(c, X))
    S.done(False, False)
    return S


def mail_shirt(o, m=MAIL, hem="hip", sleeve=.52, ease=None, front=None, vents=((0, "hip", 1.0), (180, "hip", 1.0)), neck=(9.2, 0), collar=0.0, brass=None, edge=True, label="mail", arm=(1.6, 1.5, 1.7), flare=1.5, cinch=(), full=(1.03, 1.05, 1.08), ragged=1.0, holes=0, **kw):
    """shirt of riveted rings, heavy, hangs in small folds. hem and sleeve as in o.top; front=[(height, gap)] when it opens in front; brass = height of a hem of brass rings in cm; collar = cm of a standing mail collar;
    edge: real rings at the borders; ragged 0..2; holes: number of torn places. -> Cloth"""
    know(m)
    ease = ease or dict(chest=1.0, waist=1.6, hip=2.0)
    ar = list(kw.pop("areas", []))
    size = float(next((x[5:] for x in m.split() if x.startswith("size=")), .85))
    if brass:
        b = know("chainmail #b8924a rust=.05 " + " ".join(x for x in m.split()[1:] if x.startswith("size=")))
        zh = Z(hem) + brass * CM
        ar += [(lambda P: np.where(raw(o).is_arm(P), (sleeve - brass / 62 - o.limb_place(P, "arm")[0]) * 4.5, P[:, 2] - zh), b)]
    cuts = dict(kw.pop("cuts", None) or {})
    for i in range(int(holes)):
        g = np.random.default_rng(i + 11)
        z, a, rr = g.uniform(7.2, 9.6), math.radians(g.choice([-1, 1]) * g.uniform(8, 60) + (180 if i % 3 == 2 else 0)), g.uniform(.10, .20)
        cuts["hole%d" % i] = lambda P, z=z, a=a, rr=rr: rr - np.hypot(np.hypot(P[:, 0] - .3 - 1.1 * math.cos(a), P[:, 1] - 1.2 * math.sin(a)) * .8, (P[:, 2] - z) * .7)
    c = o.top(label, m, fabric="mail", hem=hem, sleeve=sleeve, ease=ease, front=front, vents=[v for v in vents if Z(hem) < Z(v[1]) - .1] if vents else (), neck=neck, arm=arm, flare=flare, full=full, cinch=cinch, thick=.3, areas=ar, h=kw.pop("h", .15), cuts=cuts, **kw)
    rings_uv(o, c)
    if collar:
        o.collar(c, collar, mat=m, thick=.35, lean=.05)
    if edge:
        for e in ("hem", "cuff", "armhole") + tuple("hole%d" % i for i in range(int(holes))):
            if e in c.cuts and c.edges(e):
                rings(o, c, e, size=size, ragged=ragged, m=b if brass and e in ("hem", "cuff") else m)
    return c


# ================================================================ pieces for own designs
def patch(S, F, s0, s1, a=0, width=20, t=.2, m=STEEL, lift=.1, corner=2.0, top=None, bottom=None, taper=1.0, dish=0.0, rows=9, cols=15, w=None, name=None, rigid=True, **kw):
    """a curved plate on a form F: from height s0 to s1 round the angle a, width cm (taper = width of the lower end as a share), rounded corners (cm);
    top, bottom = fn(u -1..1) -> cm added to the edges; dish: cm the middle stands out"""
    L = (F.L if F.where == "arm" else 1.0) if isinstance(F, Form) else 1.0
    v, u = np.linspace(0, 1, rows), np.linspace(-1, 1, cols)
    h = abs(s1 - s0) * L / CM
    if corner:                                                  # rows close together at the ends
        c = min(corner, h * .45, width * .45)
        x = c * (1 - np.cos(np.linspace(0, np.pi / 2, 5))) / h
        v = np.concatenate([x, np.linspace(x[-1], 1 - x[-1], max(rows - 6, 3))[1:-1], 1 - x[::-1]])
        e = np.clip(c - np.minimum(v, 1 - v) * h, 0, c)
        cut = c - np.sqrt(np.maximum(c * c - e * e, 0))
    else:
        cut = 0 * v
    half = width / 2 * (taper + (1 - taper) * v) - cut
    lo = s0 + (np.array([bottom(x) for x in u]) if bottom else 0 * u) * CM / L
    hi = s1 + (np.array([top(x) for x in u]) if top else 0 * u) * CM / L
    SS = lo[None] + (hi - lo)[None] * v[:, None]
    R = F.radius(np.full(len(v), (s0 + s1) / 2) + 0 * v, np.full(len(v), float(a)))
    A = a + np.degrees(u[None] * half[:, None] * CM / R[:, None])
    l = lift(u[None], v[:, None]) if callable(lift) else lift
    l = l + dish * (1 - u[None] ** 2) * (1 - (2 * v[:, None] - 1) ** 2)
    P, N = F.at(SS, A, l)
    return S.slab(P, N, t, m, w=S.rigid(P, w) if rigid else w, name=name, **kw)


def boss(S, F, s, a=0, r=7.0, profile=None, h=1.0, t=.2, m=STEEL, w=None, seg=40, rows=12, name=None, lift=.1, ry=None):
    """round plate on a form: mirror plates, discs, knee caps. profile = [(share of the radius, height cm), ...]; h: height of a plain dome"""
    x = np.linspace(.03, 1, rows) if not profile else np.unique(np.concatenate([np.linspace(.03, 1, rows)] + [[q, min(q + .012, 1)] for q, _ in profile if 0 < q < 1]))[::-1][::-1]
    z = np.interp(x, *zip(*sorted(profile))) if profile else h * np.sqrt(np.clip(1 - x * x * .98, 0, 1))
    b = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    X, Y = np.cos(b)[None] * x[:, None] * r, np.sin(b)[None] * x[:, None] * (ry or r)
    L = F.L if F.where == "arm" else 1.0
    R = F.radius(np.asarray(s, float), np.asarray(a, float))
    c0 = F.at(s, a)[0]
    P, N = F.at(s + Y * CM / L, a + np.degrees(X * CM / R), 0)
    n = unit(N.mean((0, 1)))
    low = ((P - c0) @ n).min()                                  # stiff: flatter than the body below
    f = P - ((P - c0) @ n)[..., None] * n * .55
    P = f + n * ((lift + z)[:, None] * CM)[..., None] + n * max(0, -low * .0)
    g = np.gradient(z, x * r)
    d = unit(P - P.mean(1, keepdims=True))
    M = unit(n - d * (np.clip(g, -2, 2))[:, None, None])
    return S.slab(P[::-1], M[::-1], t, m, wrap=True, w=S.rigid(P, w), name=name)


def lamellae(S, F, z0, z1, a0, a1, rows, cols, m=STEEL, t=.12, lap=(1.0, .5), over="down", lift=.1, rise=.30, corner=.5, w=None, stagger=False, rivet=None, r=.28, at=((.5, .8),), cols_=3, skip=None):
    """rows and columns of small stiff plates on a form (each its own piece). lap = cm they overlap (height, width); over: "down" = the upper row lies over the lower, "up" = the lower over the upper"""
    L = F.L if F.where == "arm" else 1.0
    H = (z1 - z0) / rows
    out = []
    for i in range(rows):
        for j in range(cols):
            if skip and skip(i, j):
                continue
            da = (a1 - a0) / cols
            s0, s1 = z0 + i * H, z0 + (i + 1) * H
            zc = (s0 + s1) / 2
            R = float(F.radius(np.asarray(zc), np.asarray((a0 + a1) / 2)))
            g = math.degrees(lap[1] * CM / R)
            ac = a0 + (j + .5) * da + (da / 2 if stagger and i % 2 else 0)
            wd = abs(math.radians(abs(da) + g)) * R / CM
            k = (lambda u, v: lift + rise * (1 - v) + .06 * (j % 2)) if over == "down" else (lambda u, v: lift + rise * v + .06 * (j % 2))
            b, e = (s0 - lap[0] * CM / L, s1) if over == "down" else (s0, s1 + lap[0] * CM / L)
            p = patch(S, F, b, e, ac, wd, t, m, k, corner, rows=3, cols=cols_, w=w, grow=False, back=False)
            if rivet:
                p.spots(at, r=r, m=rivet, h=.6)
            out.append(p)
    return out


def shell_grow(S, F, z0, z1, a0=-180, a1=180, lift=.5, w=None):
    """one simple outer surface for many small plates, so that later straps lie over them"""
    P, N = F.at(np.linspace(z0, z1, 14)[:, None], np.linspace(a0, a1, 37)[None], lift)
    g = grid(P)
    g = g if (g.normals() * N.reshape(-1, 3)).sum() > 0 else g.flip()
    S.outer.append(S.weigh(g, w))


def around(o, c, A, H):
    """places on the shell of a garment by angle and height -> (n, 3), nan where nothing is"""
    A, H = np.broadcast_arrays(np.asarray(A, float), np.asarray(H, float))
    tree, mid = c._tree()[0], c.axes["mid"](H.ravel())
    out = np.full((A.size, 3), np.nan)
    for i, (a, z, x) in enumerate(zip(np.radians(A.ravel()), H.ravel(), mid)):
        d = np.array([math.cos(a), math.sin(a), 0])
        h = tree.ray_cast(np.array([x, 0, z]) + d * 5, -d, 5)
        if h[0] is not None:
            out[i] = h[0]
    return out.reshape(A.shape + (3,))


def free(o, c, B, margin=1.0, arms=False):
    """True where places B on the shell are cloth, at least margin cm from every cut edge"""
    B = B.reshape(-1, 3)
    ok = np.isfinite(B[:, 0])
    Q = np.where(ok[:, None], B, 0)
    for fn in c.cuts.values():
        ok &= fn(Q) < -margin * CM
    return ok & (o.is_arm(Q) if arms else ~o.is_arm(Q))


def studs(o, c, step_=(5, 5), head=None, r=.45, m=BRASS, stagger=False, margin=1.6, arms=True, where=None, z=(0, 11), lift=.0, label=None, h=.6):
    """rows of rivet heads all over a garment c (brigandine, Qing armour, coat of ten thousand nails). step_ = (across, down) cm; head: own small part; where(P) -> bool"""
    S = Suit(o, label or c.label + "_studs", lambda V: o._from(c, V))
    b = c.part.at["base"]
    zs = np.arange(min(b[~o.is_arm(b)][:, 2].max(), z[1]), max(b[:, 2].min(), z[0]), -step_[1] * CM)
    xf, xb, yw = c.o_shell if hasattr(c, "o_shell") else [np.interp(9.0, o.zz, o.g[:, k]) for k in range(3)]
    n = int(round(np.pi * ((xf - xb) / 2 + yw) / (step_[0] * CM)))
    a = np.arange(n) * 360 / n
    B = [around(o, c, a + (180 / n if stagger and i % 2 else 0), zz) for i, zz in enumerate(zs)]
    B = np.array(B).reshape(-1, 3)
    B = B[free(o, c, B, margin)]
    if arms and "cuff" in c.cuts:
        for sd in (1, -1):
            L = np.linalg.norm(o.arm_axis()[1] - o.arm_axis()[0]) + np.linalg.norm(o.arm_axis()[2] - o.arm_axis()[1])
            t = np.arange(.03, 1, step_[1] * CM / L)
            k = max(4, int(round(2 * np.pi * .62 / (step_[0] * CM))))
            T, A = np.meshgrid(t, np.arange(k) * 360 / k, indexing="ij")
            Q = o.on_arm(c, T.ravel(), A.ravel(), sd)
            B = np.concatenate([B, Q[free(o, c, Q, margin, True)]])
    if where is not None:
        B = B[where(B)]
    P, N = c.at(B, c.thick + lift * CM)
    S.stamp(head or dome(r, h, m, 7), P, N)
    return S.done(False, False)


def triplet(r=.32, m=BRASS, gap=.62):
    """three small rivets in a triangle (brigandine)"""
    q = dome(r, .7, m, 6)
    return join([q.move(0, gap * .6, 0), q.move(-gap * .55, -gap * .35, 0), q.move(gap * .55, -gap * .35, 0)])


# ================================================================ cloth and leather body armour
def m_quilt(name, c="#cfc4a4", size=4.0, shape="diamond", colors=None, tile_=0.0, depth=1.0, thread=None, kind="cotton", dirt=.35, wear=.3, seed=0, rough=.88, tri=1.0, sheen=.15, **kw):
    """quilted cloth, padded between the seams. size = distance of the seams in cm, shape diamond square lines (down) hoops (round the body);
    colors=#a,#b,#c...: bold patchwork of triangles, tile_ = size of a patch in cm"""
    n = mat.Net(name)
    c = mat.rgb(c)
    M_ = lambda *a, **k: n.math(*a, **k)
    turn = .7854 if shape == "diamond" else 0.0
    uv = n.uv(1 / (size * CM), turn)
    x, y = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=uv) for k in (0, 1))
    f = lambda q: M_("MULTIPLY", M_("ABSOLUTE", M_("SUBTRACT", M_("FRACT", q), .5)), 2.0)
    fx, fy = f(x), f(y)
    e = fx if shape == "lines" else fy if shape == "hoops" else M_("MAXIMUM", fx, fy)
    pil = M_("SUBTRACT", 1, M_("POWER", e, 3.2))
    if shape in ("diamond", "square"):
        pil = M_("MULTIPLY", M_("SUBTRACT", 1, M_("POWER", fx, 3.2)), M_("SUBTRACT", 1, M_("POWER", fy, 3.2)))
    if colors:
        q = [mat.rgb(k) for k in str(colors).split(",")]
        t = n.uv(1 / ((tile_ or size * 2) * CM), 0.0)
        a, b = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=t) for k in (0, 1))
        half = M_("GREATER_THAN", M_("ADD", M_("FRACT", a), M_("FRACT", b)), 1.0) if tri else 0.0
        i = M_("ADD", M_("ADD", M_("FLOOR", a), M_("MULTIPLY", M_("FLOOR", b), 2.0)), M_("MULTIPLY", half, 1.0 + (len(q) > 3)))
        i = M_("MODULO", M_("ADD", i, 600.0), float(len(q)))
        col = q[0] + (1,)
        for k in range(1, len(q)):
            col = n.mix(M_("GREATER_THAN", i, k - .5), col, q[k])
    else:
        col = n.mix(n.ramp(n.noise(.8, 4, .6, seed=seed), .3, .7), mat.shade(c, .86), mat.shade(c, 1.1))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(9, 4, .7, seed=seed + 1), .35, .75), .3), col, (.62, .58, .52), "MULTIPLY")
    col = n.mix(M_("MULTIPLY", n.ramp(e, .86, .99), .75), col, mat.rgb(thread) if thread else (.25, .2, .16), "MULTIPLY" if not thread else "MIX")
    if wear:
        col = n.mix(M_("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear), col, (.5, .45, .38))
    col = n.mix(M_("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, (.4, .35, .3), "MULTIPLY")
    col = mat.grime(n, col, dirt, seed)
    w = M_("MULTIPLY", n.wave(.314 / .022, n.uv(1.0), "X", .4), n.wave(.314 / .022, n.uv(1.0), "Y", .4))
    nm = n.bump(w, .2, .007)
    nm = n.bump(n.noise(3.2, 4, .6, dist=.6, seed=seed), .35, .06, nm)
    nm = n.bump(pil, .85, size * CM * .22 * depth, nm)
    return n.finish(col, rough, 0, nm, Sheen_Weight=sheen, Specular_IOR_Level=.25)


def m_rawhide(name, c="#8a6a48", rough=.5, wear=.4, dirt=.35, seed=0, paint=None, coat=.0, **kw):
    """thick hide, scraped and hardened: blotches, cracks, darker rims"""
    n = mat.Net(name)
    c = mat.rgb(c)
    a, b = n.noise(.9, 6, .65, seed=seed), n.noise(5.5, 6, .75, dist=1.0, seed=seed + 1)
    col = n.mix(n.ramp(a, .3, .7), mat.shade(c, .62), mat.shade(c, 1.22))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .48, .78), .45), col, mat.shade(c, .5))
    cr = n.voronoi(2.6, vec=n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.rest(1, seed), i1=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(1), Scale=2.0)), feature="DISTANCE_TO_EDGE")
    k = n.math("MULTIPLY", n.ramp(cr, .035, .0), n.ramp(a, .5, .65))
    col = n.mix(n.math("MULTIPLY", k, .7), col, mat.shade(c, .25))
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .4), wear), col, mat.toward(mat.shade(c, 1.8), (.5, .4, .3), .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .5), .6), col, mat.shade(c, .35))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(n.noise(14, 5, .7, seed=seed), .3, .02)
    nm = n.bump(k, -.5, .02, nm)
    nm = n.bump(b, .25, .06, nm)
    return n.finish(col, n.math("ADD", rough - .1, n.math("MULTIPLY", b, .22), clamp=True), 0, nm, Coat_Weight=coat, Coat_Roughness=.25, Specular_IOR_Level=.42)


OWN.update(quilted=m_quilt, rawhide=m_rawhide)


def vest(o, m, hem="hip", label="vest", sleeve=None, front=None, ease=None, fabric="quilt", thick=.7, flare=1.5, vents=(), full=(1.0, 1.02, 1.03), neck=(9.2, 0), armhole=-1.0, arm=(2.2, 2.0, 2.0), **kw):
    """the padded or leather garment below brigandines, scale coats, quilted armour (o.top with values that make it stiff)"""
    know(m)
    c = o.top(label, m, fabric=fabric, hem=hem, sleeve=sleeve, front=front, ease=ease or dict(chest=1.6, waist=1.4, hip=2.2), flare=flare, vents=vents, full=full, neck=neck, armhole=armhole, arm=arm, straight=kw.pop("straight", .35), thick=thick, h=kw.pop("h", .14), **kw)
    rings_uv(o, c)
    return c


def brigandine(o, m="velvet #5a1420", hem="hip", sleeve=None, rivet="gold wear=.4", step_=(4.6, 3.4), front="buckles", trim=None, label="brigandine", **kw):
    """European brigandine: small plates riveted inside a cover of velvet, fustian or leather, rivets in threes; front="buckles" or "laced" or None. -> Cloth"""
    c = vest(o, m, hem, label, sleeve, fabric="leather", thick=.55, **kw)
    studs(o, c, step_, triplet(.30, rivet), stagger=True, margin=1.3, where=(lambda B: (np.abs(B[:, 1]) > 1.6 * CM) | (B[:, 0] < 0)) if front else None)
    if front:                                                   # the closing edge
        o.flat(c, -.9, .9, Z(hem) + .06, 10.35, trim or m, thick=.35, lift=.05, swell=.1)
    for e in ("hem", "armhole", "neck", "cuff"):
        if e in c.cuts and c.edges(e):
            o.trim(c, e, trim or m, 1.1, inset=0)
    if front:
        S = Suit(o, label + "_front", lambda V: o._from(c, V))
        zz = np.arange(Z(hem) + .25, 10.4, .42)
        for z in zz:
            for s in (1, -1):
                B = o.front(c, np.linspace(s * .0, s * .36, 6), np.full(6, z))
                P, N = c.at(B, c.thick + .42 * CM)
                S.add(ribbon(P, N, 1.5, .16, LEATHER))
            P, N = c.at(o.front(c, [0.10], [z]), c.thick + .58 * CM)
            S.stamp(buckle(1.5, 1.7, "steel wear=.5", .13), P, N, up=(0, 1, 0))
        S.done(False, False)
    return c


def jack(o, m="canvas #a8987a", hem="hip", sleeve=None, cord="linen #d8cdb0", cell=5.0, label="jack", **kw):
    """English and Scottish jack of plates: canvas or leather with small iron plates held by trellis lines of cord. -> Cloth"""
    c = vest(o, m, hem, label, sleeve, fabric="canvas", thick=.6, **kw)
    S = Suit(o, label + "_cords", lambda V: o._from(c, V))
    cc = cell * CM
    q = tube(np.array([(0, -cell * .56, .06), (0, 0, .16), (0, cell * .56, .06)]), .14, 4, cord)
    z = np.arange(Z(hem) + .15, 10.5, cc * .8)
    n = int(round(2 * np.pi * 1.15 / cc))
    for i, h in enumerate(z):
        a = np.arange(n) * 360 / n + (i % 2) * 180 / n
        for tilt in (-1, 1):
            B = around(o, c, a + tilt * 90 / n, h + cc * .4)
            ok = free(o, c, B, 1.0)
            if ok.any():
                P, N = c.at(B[ok], c.thick)
                side = np.cross((0, 0, 1.0), N)
                S.stamp(q, P, N, up=np.array([0, 0, 1.0]) + side * .62 * tilt)
        B = around(o, c, a, h)
        ok = free(o, c, B, .8)
        if ok.any():
            P, N = c.at(B[ok], c.thick)
            S.stamp(dome(.34, .5, cord, 6), P, N)
    S.done(False, False)
    return c


def quilted(o, m="quilted #d6ccb0 size=4 shape=diamond", hem="thigh", sleeve=None, thick=1.3, binding=None, label="quilted", collar=0.0, ties=0, **kw):
    """padded armour: ichcahuipilli (Aztec, Tlaxcala, also worn by Spaniards), padded smocks, escaupil. -> Cloth"""
    kw.setdefault("ease", dict(chest=2.2, waist=2.2, hip=3.0))
    c = vest(o, m, hem, label, sleeve, fabric="quilt", thick=thick, **kw)
    for e in ("hem", "armhole", "neck", "cuff", "front", "vent0", "vent1"):
        if e in c.cuts and c.edges(e):
            o.trim(c, e, binding or m, 1.5, inset=0)
    if collar:
        o.collar(c, collar, mat=m, thick=thick * .9, lean=.0)
    if ties:
        S = Suit(o, label + "_ties", lambda V: o._from(c, V))
        for z in np.linspace(10.1, Z("waist"), ties):
            for s in (1, -1):
                P, N = c.at(o.front(c, np.linspace(s * .03, s * .22, 5), z - np.linspace(0, .28, 5) ** 1.5), c.thick + .25 * CM)
                S.add(ribbon(P, N, .8, .12, binding or "cotton #d8d0ba"))
        S.done(False, False)
    return c


def nails(o, m="velvet #6e1620", hem="thigh", sleeve=.40, nail="gold wear=.35", step_=(2.6, 2.6), r=.42, plates=True, plate="inlay #6f6d6a gold=#d9a441 size=.9", lining="silk #c9a54a", front=(("neck", .3), ("hip", .5), ("thigh", 2.5)), label="nails", **kw):
    """Indian coat of ten thousand nails (chihal'ta hazar masha): quilted velvet studded with small gilt nails, steel plates on breast, back and shoulders. -> Cloth"""
    c = vest(o, m, hem, label, sleeve, front=list(front) if front else None, vents=((180, "hip", 1.0),) if Z(hem) < 6.6 else (), flare=5, fabric="quilt", thick=.9, **kw)
    studs(o, c, step_, None, r, nail, stagger=True, margin=1.0, h=.75)
    for e in ("hem", "neck", "cuff", "front"):
        if e in c.cuts and c.edges(e):
            o.trim(c, e, lining, 1.3, inset=0)
    if plates:
        char_aina(o, plate, size=.82, sides=False, straps=False, label=label + "_plates")
    return c


def scale_coat(o, m="oldbronze", base="leather #4a3020", hem="hip", sleeve=None, size=(3.4, 4.4), shape="round", step_=(3.0, 2.6), trim=None, bulge=.35, label="scales", front=None, z=None, t=.1, **kw):
    """coat covered with overlapping scales: Vietnam, Java, Burma, Bugis, lacquered leather too (m="urushi #5a1712"). -> Cloth"""
    c = vest(o, base, hem, label, sleeve, front=front, fabric="leather", thick=.4, **kw)
    b = c.part.at["base"]
    S = Suit(o, label + "_plates", lambda V: o._from(c, V))
    q = tile(size[0], size[1], t, m, shape, bulge=bulge, seg=4, rows=3)
    q = q.keep(q.normals()[q.lv[q.fs[:-1]]][:, 2] > -.4)
    top = z[1] if z else 10.45
    zs = np.arange(top, max(b[:, 2].min(), z[0] if z else 0) + size[1] * CM * .75, -step_[1] * CM)
    n = int(round(2 * np.pi * 1.18 / (step_[0] * CM)))
    for i, h in enumerate(zs):
        B = around(o, c, (np.arange(n) + (i % 2) * .5) * 360 / n, h)
        ok = free(o, c, B, .3)
        if ok.any():
            P, N = c.at(B[ok], c.thick + .16 * CM)
            N = unit(N * (1, 1, .5) + (0, 0, .10))
            S.stamp(q, P, N)
    if "cuff" in c.cuts and sleeve:
        L = 61.0
        for sd in (1, -1):
            k = max(8, int(round(2 * np.pi * .66 / (step_[0] * CM))))
            for i, x in enumerate(np.arange(.02, sleeve - size[1] * .7 / L, step_[1] / L)):
                Q = o.on_arm(c, np.full(k, x), (np.arange(k) + (i % 2) * .5) * 360 / k, sd)
                ok = free(o, c, Q, .3, True)
                if ok.any():
                    P, N = c.at(Q[ok], c.thick + .16 * CM)
                    d = o.along(o.left(P), o.arm_axis())[3] * (1, sd, 1)
                    S.stamp(q, P, N, up=-d)
    S.done(False, False)
    for e in ("hem", "neck", "armhole", "cuff"):
        if e in c.cuts and c.edges(e):
            o.trim(c, e, trim or base, 1.6, inset=0)
    return c


def hide_coat(o, m="hide #a98a5e", hem="thigh", sleeve=.45, fringe=5, paint=None, label="hide", thick=.5, lacing=True, **kw):
    """thick moose or elk hide tunic, as worn alone or below rod armour (Tlingit), or as a leather war shirt. paint = (material, figure name or fn) on the breast. -> Cloth"""
    c = vest(o, m, hem, label, sleeve, fabric="hide", thick=thick, full=(1.02, 1.05, 1.06), flare=5, vents=((90, "hip", 1.5), (-90, "hip", 1.5)) if Z(hem) < 6.6 else (), **kw)
    if fringe:
        S = Suit(o, label + "_fringe", lambda V: o._from(c, V))
        for e in ("hem", "cuff"):
            if e in c.cuts:
                for P, N, cl in c.edges(e):
                    S.add(o.fringe(P[::1] + N * c.thick * .5, fringe, m, step_=.9, r=.22, seed=3))
        S.done(False, False)
    if paint:
        S = Suit(o, label + "_paint", trunk_w(o))
        F = Form(o, "trunk", gap=.02, soft=(1.5, 8))
        S.add(emblem(F, FIGURES.get(paint[1], paint[1]), 9.1, 0, 26, .02, .03, paint[0], 48))
        S.done(False, False)
    return c


def leather_cuirass(o, m="rawhide #6a4a30", hem="seat", lames=0, collar=5.0, lace="leather #2a1a10", paint=None, stitched=True, sleeves=0, label="leather_cuirass", t=.55, w=None, flare=.12, gap=.9, bosses=None, neck=10.45):
    """stiff body of thick raw hide, front and back laced at the sides: Mapuche (whole, high collar), Paik of Bengal (lames=6, dark, with bosses). hem = lower edge; sleeves: lames of a shoulder piece"""
    zb = Z(hem)
    S = Suit(o, label, w or trunk_w(o, .35, 7.4, 10.2))
    F = Form(o, "trunk", gap=gap, soft=(4, 18), shape=lambda z, a, R: R + np.clip(7.6 - z, 0, 3) * flare, lo=zb - .3)
    hw = hang_w(o, follow=.45)
    mix = lambda P: {b: S.w(P).get(b, 0) * step(P[..., 2], 6.8, 7.9) + hw(P).get(b, 0) * (1 - step(P[..., 2], 6.8, 7.9)) for b in ("Pelvis", "Spine1", "Ribcage", "LLeg", "RLeg")}
    u = np.linspace(-1, 1, 41)
    for name, mid, zn, zs in (("back", 180, 10.6, 10.68), ("front", 0, neck, 10.62)):
        if lames:
            z0 = 9.0
            hh = (z0 - zb) / lames
            for k in range(lames):
                v = np.linspace(0, 1, 5)[:, None]
                e = z0 - k * hh
                P, N = F.at(e - hh * 1.25 + hh * 1.25 * v, mid + u[None] * 87, .15 + .5 * (1 - v) + (.25 if mid == 0 else 0))
                p = S.slab(P, N, t * .8, m, w=mix, name=name + str(k))
                p.dots("bottom", .9, 6, .03, .97, r=.30, m=bosses or lace) if bosses else None
            zb0 = z0 - .10
        else:
            zb0 = zb
        r = 30
        v = np.linspace(0, 1, r)
        q = (9.0 - zb0) / (zn - zb0)
        A = table([(0, 87), (max(q * .8, .02), 87), (max(q, .06), 82), (q + (1 - q) * .4, 56), (.92, 48), (1, 48)], v)
        zt = zn + (zs - zn) * np.abs(u) ** 2.2
        ZZ = zb0 + (zt - zb0)[None] * v[:, None]
        P, N = F.at(ZZ, mid + u[None] * A[:, None], .15 + (.3 if mid == 0 else 0) + (.35 if lames else 0))
        p = S.slab(P, N, t, m, w=mix if not lames else None, name=name)
        for e, a in (("top", 0), ("left", q), ("right", q), ("bottom", 0)):
            p.roll(e, .28, a=a, m=m)
        if stitched:
            for e, a in (("top", .03), ("left", q), ("right", q), ("bottom", .02)):
                if not (lames and e == "bottom"):
                    P, N = p.line(e, 1.5, a, .97, 60)
                    T = np.gradient(P, axis=0)
                    S.stamp(tube(np.array([(0, -.42, -.05), (0, 0, .12), (0, .42, -.05)]), .11, 4, lace), P, N, up=T)
    if paint:
        f = S.plates["front"]
        S.add(emblem(F, FIGURES.get(paint[1], paint[1]), 9.3 if len(paint) < 4 else paint[3], 0, paint[2] if len(paint) > 2 else 20, t * 1 + .5 + (.35 if lames else 0), .05, paint[0], 48))
    zz = np.arange(zb + .2, 9.0, .42)
    for s in (1, -1):                                           # laced sides
        for z in zz:
            a = np.linspace(80, 97, 6) * s
            P, N = F.at(np.full(6, z) + np.linspace(-.05, .05, 6), a, t + .55 + (.3 if lames else 0))
            S.add(tube(P, .16 * CM, 5, lace), mix)
    S.done()
    shoulder_straps(o, S, "leather", 5.5, leather=m.replace("rawhide", "leather").split(" paint=")[0] if m.split()[0] == "rawhide" else LEATHER, metal=lace)
    if collar:
        G = Suit(o, label + "_collar", {"Ribcage": .6, "Neck": .4})
        FN = Form(o, "neck", gap=1.0, soft=(2, 20))
        a = np.linspace(28, 332, 40)
        P, N = FN.at(10.75 + np.linspace(0, collar * CM, 5)[:, None] - .10 * np.cos(np.radians(a))[None], a[None], np.linspace(.6, .1, 5)[:, None])
        G.slab(P, N, t * .8, m, name="collar").roll("top", .25, m=m)
        G.done()
    if sleeves:
        pauldrons(o, m, sleeves, t=(-.10, .26), roll_=.2, rivet=bosses or lace, label=label + "_shoulders")
    return S


# ================================================================ Islamic world, Central Asia, India
def _strap(S, F, s0, a0, s1, a1, width=2.4, m=LEATHER, lift=.3, w=None, buckle_=BRASS, n=9, at=.5):
    """short strap lying on a form between two places, with a buckle"""
    x = np.linspace(0, 1, n)
    P, N = F.at(s0 + (s1 - s0) * x, a0 + (a1 - a0) * x, lift)
    S.add(ribbon(P, N, width, .22, m), S.rigid(P, w))
    if buckle_:
        i = int(at * (n - 1))
        S.stamp(buckle(width, width * 1.05, buckle_, .16), P[i:i + 1] + N[i:i + 1] * .24 * CM, N[i:i + 1], up=np.gradient(P, axis=0)[i:i + 1], w=S.rigid(P, w))


def mail_and_plate(o, m=MAIL, plate="plate #a08f6e rough=.32 rust=.2", style="bagtar", hem="thigh", sleeve=.52, rim=BRASS, brass=None, clasps=True, label="mail_plate", rows=6, back=True, engraved=None, **kw):
    """mail shirt with steel plates set into it. style: "bagtar" (zirh bagtar, India, Iran, Bukhara: columns of plates in front and small ones behind), "krug" (Ottoman sipahi: great disc on breast and back, small plates beside it),
    "behterets" (many small lames over the whole trunk), "yelman" (Persian, few large plates). -> Cloth of the mail; its plates are in the Suit c.suit"""
    kw.setdefault("ease", dict(chest=1.4, waist=1.8, hip=2.6))
    c = mail_shirt(o, m, hem=hem, sleeve=sleeve, brass=brass, **kw)
    S = c.suit = Suit(o, label, trunk_w(o, .35, 7.4, 10))
    F = S.forms["trunk"] = Form(o, "trunk", gap=.22, soft=(2.6, 13))
    pm = engraved or plate

    def col(a, width, z0, z1, n, mm=plate, dots=2, lift=.05, corner=.35):
        h = (z1 - z0) / n
        for k in range(n):
            s0, s1 = z0 + k * h, z0 + (k + 1) * h + .7 * CM
            p = patch(S, F, s0, s1, a, width, .16, mm, lambda u, v: lift + .22 * v, corner, rows=5, cols=7)
            if dots:
                p.spots([(x, y) for x in ((.12, .88) if dots == 2 else (.12, .5, .88)) for y in (.5,)], r=.24, m=rim)
            p.roll("top", .10, m=rim if rim != BRASS else mm), p.roll("bottom", .07)
    top = 9.55
    if style == "krug":
        for a in (0, 180) if back else (0,):
            R0, z = (13.0, 8.95) if a == 0 else (12.0, 9.0)
            prof = [(0, 2.0), (.16, 1.9), (.18, 1.3), (.55, 1.0), (.57, 1.25), (.62, 1.25), (.64, .85), (.92, .35), (.94, .6), (1, .5)]
            p = boss(S, F, z, a, R0, prof, t=.2, m=pm, rows=22, seg=64, lift=.1, name="disc%d" % a)
            b = np.arange(32) / 32
            p.spots([(x, .06) for x in b], r=.32, m=rim)
            for sg in (1, -1):
                for j, wd in enumerate((4.6, 4.6, 4.4)):
                    aa = a + sg * (42 + j * 17)
                    col(aa, wd, 7.75 + .05 * j, 9.75 - .30 * j - (.12 if a else 0), 9 - j, plate, 0, corner=.3)
        for k in range(3):
            patch(S, F, 9.98 + k * .0, 10.24, (-26, 0, 26)[k], 7.0, .16, plate, .1, .4)
            patch(S, F, 7.42, 7.72, (-30, 0, 30)[k], 8.0, .16, plate, .1, .4)
    elif style == "behterets":
        for a0, a1, n, zt in ((4, 78, 5, 9.7), (-78, -4, 5, 9.7), (102, 258, 10, 9.9)):
            lamellae(S, F, 7.5, zt, a0, a1, 12, n, plate, .12, (1.0, .35), "up", .08, .25, .3)
    else:
        big = style == "yelman"
        n = 4 if big else rows
        for sg in (1, -1):
            col(sg * (25 if not big else 27), 10.4 if not big else 12.5, 7.55, top + .12, n, pm, 2, corner=.5)
            col(sg * 61, 7.6, 7.5, top - .42, n, plate, 2, corner=.5)
            if not big:
                col(sg * 88, 5.6, 7.55, 8.95, 5, plate, 0, corner=.4)
        if back:
            for a in ((152, 174.5, 185.5 + 11, 208) if not big else (155, 205)):
                col(a, 7.4 if not big else 14, 7.55, 9.75, n + 1, plate, 2, corner=.5)
            for a in (122, 238):
                col(a, 6.4, 7.5, 9.3, n, plate, 0, corner=.4)
    if clasps and style != "krug":
        for z in np.linspace(7.75, 9.75, 5):
            _strap(S, F, z, -7, z, 7, 1.5, LEATHER, .32, buckle_=rim, at=.55)
    S.done()
    return c


def char_aina(o, m="inlay #75726e gold=#d9a441 size=1.1", size=1.0, sides=True, straps=True, lining="velvet #6e1620", gold="gold wear=.35", boss_=False, z=8.98, plain=False, label="char_aina", strap="leather #6a1f1a", back=True, corner=2.2, w=None, cusps=True):
    """the "four mirrors" of Persia, India and Central Asia: breast, back and two side plates with gold inlay, linked by straps, over mail or a quilted coat. -> Suit (plates front back left right)"""
    know(m)
    S = Suit(o, label, w or trunk_w(o, .5, 8.0, 10))
    F = S.forms["trunk"] = Form(o, "trunk", gap=.5, soft=(4.5, 22))
    W, H = 26 * size, 25 * size
    plates = [("front", 0, W, H, z)] + ([("back", 180, W, H * 1.02, z + .05)] if back else []) + ([("left", 90, 15.5 * size, 19 * size, z - .42), ("right", -90, 15.5 * size, 19 * size, z - .42)] if sides else [])
    for name, a, wd, h, zc in plates:
        s = name in ("left", "right")
        tp = (lambda u: -3.4 * size * math.exp(-(u / .62) ** 2)) if s else (lambda u: .5 * math.cos(u * 9.42)) if cusps else None
        p = patch(S, F, zc - h * CM / 2, zc + h * CM / 2, a, wd, .22, m, .25, corner, top=tp, rows=12, cols=21, name=name)
        for e in ("top", "bottom", "left", "right"):
            if lining:
                p.lining(e, .55, lining, None, wave=.05, t=.2)
            p.border(e, .9 * size, .25, m=gold, t=.09)
            p.border(e, .22, 2.0 * size, a=.09, b=.91, m=gold, t=.05)
            p.roll(e, .13, m=gold)
        q = [(x, y) for x in (.10, .90) for y in (.09, .88 if not s else .80)]
        p.spots(q, rosette(1.0 * size, gold))
        if not s and boss_:
            p.spots([(.5, .5)], rosette(4.6 * size, gold, 16))
            p.spots([(.5, .5)], dome(2.2 * size, .5, m, 24), lift=.6)
    if straps:
        ha = lambda wd: math.degrees(wd / 2 * CM / float(F.radius(np.array(8.6), np.array(45.0))))
        for sg in (1, -1):
            for zz in (z - .85 * size, z - .12 * size):
                a1, a2 = math.degrees(W / 2 * CM / float(F.radius(np.array(zz), np.array(0.0)))), math.degrees((15.5 * size if sides else -3) / 2 * CM / float(F.radius(np.array(zz), np.array(90.0))))
                _strap(S, F, zz, sg * (a1 - 6), zz, sg * (90 - a2 + 7), 2.2, strap, .42, buckle_=gold)
                if back:
                    _strap(S, F, zz, sg * (180 - a1 + 6), zz, sg * (90 + a2 - 7), 2.2, strap, .42, buckle_=None)
    S.done()
    if straps:
        f, b = S.plates["front"], S.plates.get("back")
        G = Suit(o, label + "_straps", lambda V: o_weights(o, V))
        for sg in (1, -1):
            u = .5 + sg * .36
            p1, p2 = f.at(u, .93, .15)[0], f.at(u, 1, .15)[0]
            q1, q2 = (b.at(1 - u, .93, .15)[0], b.at(1 - u, 1, .15)[0]) if b else [np.array(o.spot(180 - sg * 25, h)[0]) for h in (9.6, 10.2)]
            t = o.core.near([[.02, .80 * sg, 11.1]])[0][0]
            part, P, N = o.lay([q1, q2, t, p2, p1], 2.8, strap, thick=.3, lift=.1, label=label + "_straps", tight=14)
            i = int(len(P) * .80)
            G.stamp(buckle(2.8, 3.0, gold, .2), P[i:i + 1] + N[i:i + 1] * .05 * CM, N[i:i + 1], up=np.gradient(P, axis=0)[i:i + 1])
        G.done(False, False)
    return S


def bazuband(o, m="inlay #75726e gold=#d9a441 size=.9", gold="gold wear=.35", lining="velvet #6e1620", hand=None, sides=(1, -1), a=150, elbow=.41, plain=False, label="bazuband", strap="leather #6a1f1a", inner=True):
    """tubular steel arm guards of Persia, India and the Ottomans: long plate from beyond the elbow to the wrist, small hinged plates inside the wrist. hand = material of the flap over the back of the hand (mail, velvet) or None"""
    know(m)
    S = Suit(o, label)
    for sd in sides:
        n = "L" if sd > 0 else "R"
        W = {n + "Forearm": .55, n + "ForearmTwist01": .25, n + "ForearmTwist02": .20}
        F = Form(o, "arm", sd, gap=.55, soft=(5, 28))
        v = np.concatenate([[0, .015, .04, .08, .13], np.linspace(.2, 1, 13)])
        half = table([(0, 6), (.04, 30), (.12, 58), (.25, 78), (.45, 92), (1, 94)], v)
        s = elbow + (.975 - elbow) * v
        u = np.linspace(-1, 1, 21)
        ln = .15 + 1.0 * np.exp(-((v - .10) / .14) ** 2) + .5 * step(v, .8, 1)
        P, N = F.at(s[:, None], a + u[None] * half[:, None], ln[:, None])
        p = S.slab(P, N, .18, m, w=W, name=n + "arm")
        for e in ("left", "right", "top"):
            if not plain:
                p.border(e, .8, .2, m=gold, t=.08)
            p.roll(e, .14, m=gold if not plain else m)
        if lining:
            for e in ("left", "right", "top"):
                p.lining(e, .5, lining, None, wave=.03, t=.2)
        if not plain:
            p.spots([(.5, .22)], rosette(1.7, gold, 10)), p.spots([(.5, .90)], rosette(1.2, gold, 8))
        p.spots([(.07, .55), (.93, .55), (.07, .92), (.93, .92)], r=.36, m=gold)
        if inner:
            for k in (0, 1):
                a0 = a + 97 + k * 84
                P, N = F.at(np.linspace(.80, .97, 6)[:, None], np.linspace(a0, a0 + 80, 9)[None], np.linspace(.0, .35, 6)[:, None])
                q = S.slab(P, N, .15, m, w=W)
                q.roll("top", .12, m=gold if not plain else m), q.spots([(.5, .5)], r=.36, m=gold)
        for x in (.60, .72):
            P, N = F.at(np.full(24, x), np.linspace(a + 80, a + 280, 24), .1)
            S.add(ribbon(P, N, 1.5, .18, strap), W)
            S.stamp(buckle(1.5, 1.7, gold, .13), P[7:8] + N[7:8] * .2 * CM, N[7:8], up=np.gradient(P, axis=0)[7:8], w=W)
        if hand:
            hand_flap(S, o, sd, hand, gold)
    return S.done()


def hand_frame(o, sd=1):
    """origin at the wrist, x to the fingers, y to the thumb side (front), z out of the back of the hand"""
    E, A = o.arm_axis()[1:]
    d = unit(A - E)
    z = unit(np.array([0, 1.0, .0]) - d * d[1])                 # outwards
    return A * (1, sd, 1), d * (1, sd, 1), z * (1, sd, 1)


def hand_flap(S, o, sd, m, edge=None, length=8.5, width=8.6, t=.3, lift=1.55, plate=None):
    """flap of mail, velvet or a plate over the back of the hand (Indian and Persian arm guards, Japanese tekko)"""
    A, d, z = hand_frame(o, sd)
    y = np.cross(z, d)
    know(m)
    v, u = np.linspace(-.12, 1, 11), np.linspace(-1, 1, 13)
    k = np.sqrt(np.clip(1 - (np.clip(v - .55, 0, 1) / .45) ** 2 * .93, 0, 1)) * (.80 + .2 * step(v, -.1, .3))
    X, Y = v[:, None] * length, u[None] * width / 2 * k[:, None]
    H = lift + .35 * np.sin(np.pi * np.clip(v, 0, 1))[:, None] - 1.5 * np.abs(u[None]) ** 2.4 - .8 * np.clip(v, 0, 1)[:, None] ** 2
    P = A + (X[..., None] * d + Y[..., None] * y + H[..., None] * z) * CM
    N = unit(z + (u[None] * 1.0)[..., None] * y * np.ones((11, 1, 1)))
    w = {("L" if sd > 0 else "R") + "Hand": 1.0}
    p = S.slab(P, N, t, m, w=w, grow=False)
    if edge:
        for e in ("left", "right", "top"):
            p.roll(e, .16, m=edge)
    return p


def kneecaps(o, m="plate #9a968e rough=.3", mail=MAIL, gold=None, r=6.6, top=5.0, low=2.7, sides=(1, -1), label="knees", strap=LEATHER, plates=True):
    """round knee plates with mail above and below, as worn by sipahis, Persians, Rajputs. mail=None: the plate alone"""
    S = Suit(o, label)
    for sd in sides:
        n = "L" if sd > 0 else "R"
        F = Form(o, "leg", sd, gap=.35, soft=(3, 20))
        W = leg_w(o, sd)
        if mail:
            know(mail)
            a = np.linspace(-112, 122, 27)
            P, N = F.at(np.linspace(low, top, 21)[:, None] + (.10 * np.cos(np.radians(a * 2)))[None] * np.linspace(-1, 0, 21)[:, None], a[None], .1)
            q = S.slab(P, N, .3, mail, w=W)
        w = {n + "Leg": .5, n + "Shin": .5}
        prof = [(0, 2.6), (.3, 2.3), (.62, 1.35), (.66, 1.5), (.72, 1.45), (.76, .95), (.96, .25), (1, .3)]
        p = boss(S, F, 3.92, 8, r, prof, m=know(m), w=w, rows=16, seg=36, lift=.45, ry=r * 1.05)
        p.spots([(x, .05) for x in np.arange(12) / 12], r=.28, m=gold or m)
        if gold:
            p.spots([(0, 1.0)], rosette(1.1, gold))
        if plates and mail:
            for z0, z1 in ((3.10, 3.42), (4.46, 4.80), (4.84, 5.16) if top > 5.2 else (2.74, 3.06)):
                q = patch(S, F, z0, z1, 8, 9.5, .16, m, .45, .8, w={n + ("Leg" if z0 > 3.9 else "Shin"): 1.0})
                q.spots([(.1, .5), (.9, .5)], r=.26, m=gold or m)
        for z in (3.0, 4.75) if mail else (3.92,):
            P, N = F.at(np.full(26, z), np.linspace(70, 300, 26), .45)
            S.add(ribbon(P, N, 1.8, .2, strap), n + ("Leg" if z > 3.9 else "Shin"))
    return S.done()


def greaves(o, m="plate #9a968e rough=.3", z=(1.25, 3.45), a=(-78, 88), ridge=.5, gold=None, sides=(1, -1), label="greaves", strap=LEATHER, t=.18, knee=False):
    """shin plates (kolluk, East European and Persian leg plates)"""
    S = Suit(o, label)
    for sd in sides:
        n = "L" if sd > 0 else "R"
        F = Form(o, "leg", sd, gap=.45, soft=(5, 25))
        c, w = (a[0] + a[1]) / 2, (a[1] - a[0]) / 2
        v, u = np.linspace(0, 1, 13), np.linspace(-1, 1, 19)
        hw = w * table([(0, .82), (.12, 1), (.8, 1), (1, .72)], v)
        P, N = F.at(z[0] + (z[1] - z[0]) * v[:, None] + .10 * (1 - u[None] ** 2) * v[:, None], c + u[None] * hw[:, None], .15 + ridge * np.clip(1 - np.abs(u[None]) * 2.2, 0, 1) ** 1.5 + .5 * np.clip(.12 - v[:, None], 0, 1) / .12)
        p = S.slab(P, N, t, know(m), w=n + "Shin", name=n + "shin")
        for e in ("top", "bottom", "left", "right"):
            p.roll(e, .16, m=gold or m)
        for zz in (z[0] + .45, z[1] - .5):
            P, N = F.at(np.full(22, zz), np.linspace(a[1] - 8, a[0] + 368, 22), .15)
            S.add(ribbon(P, N, 1.7, .2, strap), n + "Shin")
    return S.done()


def mirror(o, r=8.5, z=9.35, m="silver wear=.3", back=True, rim=BRASS, straps="leather #4a2a18", label="mirror", figure=None, h=.7, plates=False):
    """round polished breast (and back) plate on straps: Kazakh and Mongol "aina", Qing hu xin jing, Turkish disc. figure: a name from FIGURES, fn(x, y) or a Part in the middle; plates: small lames above and below"""
    S = Suit(o, label, trunk_w(o, .8, 8.8, 10))
    F = S.forms["trunk"] = Form(o, "trunk", gap=.4, soft=(4, 20))
    prof = [(0, h), (.70, h * .75), (.74, h * .45), (.80, h * .7), (.90, h * .7), (.94, .25), (1, .15)]
    for a in (0, 180) if back else (0,):
        p = boss(S, F, z, a, r, prof, m=know(m), rows=16, seg=48, lift=.35, name="front" if a == 0 else "back", t=.3)
        P, N = p.line("bottom", .0, 0, 1, 60)
        S.add(tube(np.concatenate([P, P[:1]]), .26 * CM, 7, rim))
        p.spots([(x, .13) for x in np.arange(8) / 8], r=.42, m=rim)
        if isinstance(figure, Part):
            p.spots([(0, 1)], figure)
        elif figure:
            S.add(emblem(F, FIGURES.get(figure, figure), z, a, r * 1.15, .35 + .3 + h, .12, rim, 60))
    if straps:
        for sg in (1, -1):
            _strap(S, F, z + .05, sg * 38, z - .75, sg * 92, 2.2, straps, .25, buckle_=None)
            if back:
                _strap(S, F, z + .05, 180 - sg * 38, z - .75, sg * 92, 2.2, straps, .25, buckle_=None)
            _strap(S, F, z + .42, sg * 22, 10.45, sg * 42, 2.2, straps, .25, buckle_=rim)
            if back:
                _strap(S, F, z + .42, 180 - sg * 22, 10.55, 180 - sg * 44, 2.2, straps, .25, buckle_=None)
    S.done()
    if straps:
        for sg in (1, -1):
            p = F.at(10.42, sg * 41, .1)[0]
            q = F.at(10.52, 180 - sg * 43, .1)[0] if back else np.array(o.spot(180 - sg * 30, 10.3)[0])
            o.lay([p, o.core.near([[.02, .82 * sg, 11.1]])[0][0], q], 2.2, straps, thick=.25, lift=.1, label=label + "_straps", tight=12)
    return S


# ================================================================ Japan
def _cross(w=1.5, h=1.3, r=.17, m="lacing #8f1d1a"):
    q = tube(np.array([(-w / 2, -h / 2, 0), (0, 0, .2), (w / 2, h / 2, 0)]), r, 4, know(m))
    return q + q.scale((-1, 1, 1)).move(0, 0, .12)


def _pair(h=3.0, gap=.5, r=.21, m="lacing #8f1d1a", cross=True):
    """two silk cords going down side by side, crossing once (sugake)"""
    y = np.linspace(0, -h, 6 if cross else 3)
    x = gap / 2 * np.cos(np.linspace(0, np.pi, len(y))) if cross else 0 * y + gap / 2
    q = [tube(np.stack([s * x, y, .12 + .14 * np.sin(np.linspace(0, np.pi, len(y))) * (1 if s > 0 else .3)], 1), r, 5, know(m)) for s in (1, -1)]
    return join(q)


def lames(S, F, s0, a, width, n=5, h=4.2, m="urushi #17110f", lace="lacing #8f1d1a", style="kebiki", spread_=1.0, first=0.0, lift=.2, out=.20, last=True, top=None, w=None, w_each=None, knots="lacing #a3201c", up=1, t=.22, name="", pitch=.80, cols=11, corner=.5):
    """hanging row of n lacquered lames laced with silk, lower ones outside (sode, kusazuri): from s0 downwards round the angle a. style: kebiki (close lacing), sugake (pairs of cords), plain.
    up = -1 when the form's s grows downwards (arm). first: cm of open lacing above the first lame; spread_ = width of the last lame as share of the first"""
    L = F.L if F.where == "arm" else 1.0
    g = lambda c: -up * c * CM / L
    for k in range(n):
        wd = width * (1 + (spread_ - 1) * k / max(n - 1, 1))
        a0, a1 = s0 + g(first + k * h * pitch), s0 + g(first + k * h * pitch + h)
        lo, hi = (a1, a0) if up > 0 else (a0, a1)
        l = lift + out * k
        W = w_each(k) if w_each else w
        f = (lambda u, v, l=l: l + .30 * (v if up > 0 else 1 - v))
        end = k == n - 1 and last
        p = patch(S, F, lo, hi, a, wd, t, top if top and k == 0 else m, f, corner, rows=3, cols=cols, w=W, name="%s%d" % (name, k), back=True)
        p.first, p.last = k == 0, end
        q = lambda v: v if up > 0 else 1 - v                    # share from the lower edge
        if style == "kebiki":
            b0, b1 = (.62, .92) if end else (.0, .92)
            s2, s3 = sorted((lo + (hi - lo) * q(b0), lo + (hi - lo) * q(b1)))
            patch(S, F, s2, s3, a, wd - .7, .16, lace, lambda u, v, f=f, s2=s2, s3=s3, lo=lo, hi=hi: f(u, (s2 + (s3 - s2) * v - lo) / (hi - lo)) + t, 0, rows=3, cols=cols, w=W, grow=False, back=False)
        elif style == "sugake":
            m_ = max(2, int(round(wd / 4.4)))
            x = (np.arange(m_) + .5) / m_
            p.spots([(i, q(.90)) for i in x], _pair(h * (.95 if not end else .42), m=lace, cross=not end), up=None if False else (0, 0, 1))
        if end and style != "plain":
            m_ = max(4, int(round(wd / 2.1)))
            for y in (.18, .40):
                p.spots([((i + .5) / m_, q(y)) for i in range(m_)], _cross(m=knots))
    if first:                                                   # the cords it hangs on
        x = np.linspace(-.42, .42, max(3, int(width / 2.4)))
        R = float(F.radius(np.asarray(s0 * 1.0), np.asarray(float(a))))
        aa = a + np.degrees(x * width * CM / R)
        P, N = F.at(np.full(len(x), s0 + g(-.6)), aa, lift - .1)
        for i in range(len(x)):
            Q = np.array([F.at(s0 + g(z), aa[i], lift - .15 + .2 * math.sin(z / first * 3.1))[0] for z in np.linspace(-1.2, first + 1.2, 6)])
            S.add(ribbon(Q, np.repeat(N[i:i + 1], 6, 0), .95, .16, lace), w_each(0) if w_each else w)


def dou(o, m="urushi #17110f", style="okegawa", lace="lacing #1d2a4d", mon=None, z=(7.98, 10.36), rows=4, label="dou", plate=None, trim=None, gap=1.1, front_m=None, band=4.6, collar="quilted #2c3350 size=1.2 shape=square kind=cotton", shoulders=True, cords="lacing #a3201c"):
    """Japanese cuirass of the 16th and 17th century. style: okegawa (riveted smooth hoops), hotoke (one smooth plate), kebiki or sugake (laced hoops), nuinobe = sugake. mon = (material, figure name or fn, size cm[, height]) painted clan mark. -> Suit"""
    S = Suit(o, label, trunk_w(o, .55, 8.0, 10.2))
    zb, zt = Z(z[0]), Z(z[1])
    shp = lambda s, a, R: R + (1.5 * np.exp(-((s - 9.25) / .8) ** 2) * (.35 + .65 * np.cos(np.radians(a)) ** 2) + .9 * np.clip((zb + .28 - s) / .28, 0, 1) ** 1.5 + .4) * CM
    F = S.forms["trunk"] = Form(o, "trunk", gap=gap, soft=(6, 24), shape=shp)
    zp = 9.08
    a = np.linspace(-180, 180, 61)[:-1] - 90                     # seam below the right arm
    laced = style in ("kebiki", "sugake")
    n = 1 if style == "hotoke" else rows
    H = (zp - zb) / n
    for k in range(n):
        s0, s1 = zb + k * H - (.0 if k == 0 else .35 * CM), zb + (k + 1) * H + .5 * CM
        P, N = F.at(np.linspace(s0, s1, 4 if n > 1 else 14)[:, None], a[None], .10 + (.26 * np.linspace(1, 0, 4)[:, None] if n > 1 else 0))
        p = S.slab(P, N, .25, m, wrap=True, name="hoop%d" % k)
        if style == "okegawa":
            p.dots("top", 1.0, 9, r=.24, m=m, h=.5)
        if laced:
            if style == "kebiki":
                P, N = F.at(np.linspace(s0 + (.9 if k else .6) * CM, s1 - .9 * CM, 3)[:, None], a[None], .10 + .26 * np.linspace(.8, .2, 3)[:, None] + .25)
                S.slab(P, N, .15, lace, wrap=True, grow=False, back=False)
            else:
                b = np.arange(0, 360, 14.4)
                P, N = F.at(np.full(len(b), s1 - .7 * CM), b, .40)
                S.stamp(_pair((s1 - s0) / CM * .82, m=lace), P, N)
    S.plates["hoop0"].roll("bottom", .22)
    u = np.linspace(-1, 1, 27)
    for name, mid, top, aw, cnt in (("front", 0, zt, 47, 2), ("back", 180, zt + .22, 45, 2)):
        zz = [zp - .02, zp + (top - zp) * .36, zp + (top - zp) * .70, top] if style != "hotoke" else [zp - .4, zp + (top - zp) * .74, top]
        for k in range(len(zz) - 1):
            s0, s1 = zz[k] - (.4 * CM if k else 0), zz[k + 1] + (.4 * CM if k < len(zz) - 2 else 0)
            v = np.linspace(0, 1, 6)
            A = np.interp(s0 + (s1 - s0) * v, [zp - .4, zp - .02, zp + .18, zp + .5, top], [80, 76, 60, aw + 3, aw])
            last = k == len(zz) - 2
            up = .10 * np.abs(u) ** 2.5 if last and name == "front" else 0 * u
            P, N = F.at(s0 + (s1 - s0) * v[:, None] + up[None] * v[:, None], mid + u[None] * A[:, None], .12 + .24 * (1 - v[:, None]) + (.45 * v[:, None] ** 2 if last else 0))
            p = S.slab(P, N, .25, plate if plate and last else m, name=name + str(k))
            if last:
                p.roll("top", .30), p.roll("left", .16), p.roll("right", .16)
                p.spots([(x, .5) for x in (.12, .5, .88)], r=.45, m=trim or BRASS)
            else:
                p.roll("left", .16, a=.3), p.roll("right", .16, a=.3)
                if style == "okegawa":
                    p.dots("top", 1.0, 7, .05, .95, r=.24, m=m, h=.5)
                if laced:
                    if style == "kebiki":
                        P, N = F.at(s0 + (s1 - s0) * np.linspace(.08, .80, 4)[:, None], mid + u[None] * (np.interp(np.linspace(.08, .8, 4), v, A) - 3)[:, None], .12 + .24 * np.linspace(.9, .2, 4)[:, None] + .25)
                        S.slab(P, N, .15, lace, grow=False, back=False)
                    else:
                        p.spots([(x, .86) for x in np.linspace(.1, .9, 6)], _pair((s1 - s0) / CM * .8, m=lace))
        S.plates[name] = S.plates[name + str(len(zz) - 2)]
    if mon:
        mm, fig, size = mon[:3]
        S.add(emblem(F, FIGURES.get(fig, fig), mon[3] if len(mon) > 3 else 9.12, 0, size, .80, .03, mm, 54))
    b = np.linspace(-1, 1, 5)                                    # closing cords below the right arm
    for zc in (zb + .35, zb + .85):
        P, N = F.at(np.full(5, zc), -90 + b * 6, .62)
        S.add(tube(P, .22 * CM, 5, know(cords))), S.stamp(dome(.5, .8, cords, 7), P[2:3], N[2:3])
    S.done()
    if shoulders:
        f, bk = S.plates["front"], S.plates["back"]
        G = Suit(o, label + "_straps", lambda V: o_weights(o, V))
        for sg in (1, -1):
            u1 = .5 + sg * .36
            t = o.core.near([[.0, .84 * sg, 11.2]])[0][0]
            q = [bk.at(1 - u1, .80, .3)[0], bk.at(1 - u1, 1, .4)[0], t, f.at(u1, 1.0, .9)[0] + (0, 0, .16)]
            part, P, N = o.lay(q, 5.4, m, thick=.4, lift=.35, label=label + "_straps", tight=10)
            e = P[-1]
            for d in (-.6, .6):                                 # loops and toggles
                w = np.array([0, d * CM * 2, 0])
                G.add(tube(np.array([e + w + N[-1] * .15, (e + f.at(u1, .55, .7)[0]) / 2 + w * .8 + N[-1] * .06, f.at(u1, .45, .5)[0] + w * .5]), .20 * CM, 5, know(cords)))
            G.stamp(tube([(-1.5, 0, 0), (0, 0, .2), (1.5, 0, 0)], [.3, .42, .3], 8, "horn"), f.at(u1, .52, .8)[0][None], N[-1:])
            k = np.linspace(len(P) * .42, len(P) * .80, 8).astype(int)      # kohire: little wing beside the neck strap
            T = unit(np.gradient(P, axis=0))
            O = unit(np.cross(N, T)) * sg
            O = O * np.sign(O[len(O) // 2, 1] * sg)
            x = np.sin(np.linspace(.35, np.pi - .35, 8))
            rows = np.stack([P[k] + O[k] * (2.2 + j * 4.2 * x[:, None]) * CM + N[k] * (.15 + .1 * j) * CM + np.array([0, 0, -1.0]) * (j ** 1.6 * 2.6 * x[:, None]) * CM for j in np.linspace(0, 1, 5)])
            nn = unit(N[k][None] + O[k][None] * np.linspace(0, 1, 5)[:, None, None])
            G.slab(rows, np.broadcast_to(nn, rows.shape).copy(), .6, collar or lace)
        if collar:
            FN = Form(o, "neck", gap=1.1, soft=(2, 20))
            aa = np.linspace(48, 312, 36)
            P, N = FN.at(10.72 + np.linspace(0, 3.2 * CM, 4)[:, None] - .10 * np.cos(np.radians(aa))[None], aa[None], .2)
            G.slab(P, N, .6, collar, w={"Ribcage": .7, "Neck": .3})
        G.done(True)
    return S


def kusazuri(o, m="urushi #17110f", lace="lacing #1d2a4d", style="kebiki", panels=7, rows=5, h=4.6, z=7.98, first=2.6, label="kusazuri", spread_=1.16, last=None, flare=.20, gap=1.0, skip=()):
    """tassets of a Japanese cuirass: panels of laced lames all round the hips"""
    zz = Z(z)
    S = Suit(o, label)
    F = Form(o, "trunk", gap=gap, soft=(6, 24), shape=lambda s, a, R: R + np.clip(zz - s, 0, 3) * flare, lo=4.4)
    w = hang_w(o, 7.4, 5.4, .75)
    g = float(np.mean([F.radius(np.array(7.2), np.array(float(a))) for a in range(0, 360, 20)])) * 2 * np.pi / CM / panels
    for i in range(panels):
        a = i * 360 / panels
        if i in skip:
            continue
        a = (a + 180) % 360 - 180
        for_ = lambda k, a=a: S.rigid(F.at(np.array([zz - (first + (k + .5) * h * .8) * CM]), np.array([a]))[0], w)
        lames(S, F, zz, a, g * .93, rows, h, m, lace, style, spread_, first, .15, w_each=for_, name="p%d_" % i, cols=9, **({"top": last} if last else {}))
    return S.done()


def sode(o, m="urushi #17110f", lace="lacing #1d2a4d", style="kebiki", rows=6, h=4.2, width=21, t=-.03, a=88, label="sode", top="urushi #17110f", sides=(1, -1), gap=1.3, cords="lacing #a3201c", spread_=1.05):
    """Japanese shoulder guards"""
    S = Suit(o, label)
    for sd in sides:
        n = "L" if sd > 0 else "R"
        F = Form(o, "arm", sd, gap=gap, soft=(6, 30))
        W = {n + "Arm": .75, n + "Shoulder": .25}
        P, N = F.at(np.linspace(t - .05, t + .012, 5)[:, None], (a + np.linspace(-52, 52, 13))[None], np.linspace(1.2, .3, 5)[:, None])
        p = S.slab(P, N, .28, top, w=W, name=n + "top")
        p.roll("bottom", .25), p.spots([(.15, .55), (.5, .55), (.85, .55)], r=.45)
        lames(S, F, t, a, width, rows, h, m, lace, style, spread_, 0, .2, out=.12, w=W, up=-1, name=n)
        for x in (-26, 26):
            Q = np.array([F.at(t - .01 - q, a + x * (1 - q * 2), .8)[0] for q in np.linspace(0, .13, 5)])
            S.add(tube(Q, .25 * CM, 5, know(cords)), W)
    return S.done()


def kote(o, cloth="cloth pat=wave,#2a3558,#8f9bb8 kind=cotton size=.6", m="urushi #17110f", mail="chainmail #55524f size=.75", splints=7, hand=True, sides=(1, -1), label="kote", lace="lacing #a3201c", upper=True):
    """Japanese armoured sleeves: cloth, mail, long splints on the forearm, plates on upper arm, elbow and hand"""
    S = Suit(o, label)
    know(cloth)
    a = np.linspace(0, 360, 31)[:-1]
    for sd in sides:
        n = "L" if sd > 0 else "R"
        F = Form(o, "arm", sd, gap=.25, soft=(1.6, 14))
        W = arm_w(o, sd)
        s = np.linspace(.05, .985, 40)
        puff = .55 * step(s, .55, .40) + .12 * np.sin(s * 70) * step(s, .4, .5) * step(s, .62, .5)
        P, N = F.at(s[:, None], a[None], puff[:, None] + .12 * np.sin(s[:, None] * 42 + 2 * np.sin(np.radians(a))[None]))
        S.slab(P, N, .25, cloth, w=W, wrap=True)
        G = Form(o, "arm", sd, gap=.35, soft=(5, 26))
        P, N = G.at(np.linspace(.56, .965, 14)[:, None], (np.linspace(22, 238, 25))[None], .22)
        S.slab(P, N, .22, mail, w=W, grow=False)
        for i in range(splints):
            x = 130 + (i - (splints - 1) / 2) * 200 / splints
            p = patch(S, G, .575, .955, x, 2.5, .2, m, .45, .5, taper=1.15, rows=9, cols=5, w={n + "Forearm": .55, n + "ForearmTwist01": .25, n + "ForearmTwist02": .2})
            p.spots([(.5, .06), (.5, .94)], r=.22, m=BRASS)
        for y in (.62, .76, .90):
            P, N = G.at(np.full(20, y), np.linspace(238, 382, 20), .15)
            S.add(ribbon(P, N, .7, .15, lace), {n + "Forearm": .55, n + "ForearmTwist01": .25, n + "ForearmTwist02": .2})
        p = boss(S, G, .505, 168, 4.0, [(0, 1.7), (.4, 1.4), (.45, 1.1), (.9, .3), (1, .25)], m=m, w={n + "Arm": .5, n + "Forearm": .5}, rows=10, seg=24, lift=.5)
        if upper:
            P, N = G.at(np.linspace(.14, .40, 10)[:, None], np.linspace(30, 190, 19)[None], .72)
            S.slab(P, N, .22, mail, w=n + "Arm", grow=False)
            for i in range(5):
                p = patch(S, G, .165, .385, 110 + (i - 2) * 27, 2.6, .2, m, .95, .5, rows=8, cols=5, w=n + "Arm")
                p.spots([(.5, .08), (.5, .92)], r=.22, m=BRASS)
        if hand:
            hand_flap(S, o, sd, m, None, 8.0, 8.4, .22)
    return S.done()


def haidate(o, cloth="cloth pat=wave,#2a3558,#8f9bb8 kind=cotton size=.6", m="urushi #17110f", mail="chainmail #55524f size=.75", z=(4.15, 6.8), rows=4, cols=5, a=(-42, 100), sides=(1, -1), label="haidate"):
    """Japanese thigh guards: a split apron whose lower half carries small plates"""
    S = Suit(o, label)
    know(cloth)
    for sd in sides:
        n = "L" if sd > 0 else "R"
        F = Form(o, "leg", sd, gap=.5, soft=(4, 20), lo=3.4)
        w = lambda P, n=n: {n + "Leg": 1 - .75 * step(P[..., 2], 6.0, 7.2), "Pelvis": .75 * step(P[..., 2], 6.0, 7.2)}
        aa = np.linspace(a[0], a[1], 25)
        fl = lambda s: .35 * np.clip(5.2 - s, 0, 2)
        P, N = F.at(np.linspace(z[0], z[1], 20)[:, None], aa[None], .1 + 2.0 * np.clip(5.0 - np.linspace(z[0], z[1], 20), 0, 1)[:, None])
        c = S.slab(P, N, .35, cloth, w=w)
        for e in ("left", "right", "bottom"):
            c.border(e, 1.6, .1, m="broadcloth #3a2018", t=.12)
        zz = np.linspace(z[0] + .14, z[0] + 1.45, rows + 1)
        for i in range(rows):
            zc = (zz[i] + zz[i + 1]) / 2
            for j in range(cols):
                x = a[0] + (a[1] - a[0]) * (j + .5) / cols
                wd = math.radians((a[1] - a[0]) / cols) * float(F.radius(np.array(zc), np.array(x))) / CM * .97
                p = patch(S, F, zz[i], zz[i + 1] + .3 * CM, x, wd, .18, m, .5 + 2.0 * max(5.0 - zc, 0), .6, rows=4, cols=5, w=n + "Leg", dish=.2, back=False, grow=False)
                p.spots([(.5, .85)], r=.2, m=m)
        P, N = F.at(np.linspace(z[0] + 1.55, z[0] + 1.85, 3)[:, None], aa[None], .55)
        S.slab(P, N, .2, mail, w=n + "Leg", grow=False)
    return S.done()


def suneate(o, m="urushi #17110f", cloth="cloth pat=wave,#2a3558,#8f9bb8 kind=cotton size=.6", mail="chainmail #55524f size=.75", splints=7, knee=True, z=(1.2, 3.45), sides=(1, -1), label="suneate", ties="cotton #2a3558"):
    """Japanese shin guards: splints and mail on cloth with a quilted standing knee; splints=0: three smooth plates"""
    S = Suit(o, label)
    know(cloth)
    for sd in sides:
        n = "L" if sd > 0 else "R"
        w = n + "Shin"
        F = Form(o, "leg", sd, gap=.3, soft=(4, 22))
        P, N = F.at(np.linspace(z[0], z[1], 16)[:, None], np.linspace(-128, 140, 29)[None], .1)
        c = S.slab(P, N, .35, cloth, w=w)
        for e in ("top", "bottom"):
            c.border(e, 1.2, .1, m="broadcloth #3a2018", t=.12)
        if splints:
            P, N = F.at(np.linspace(z[0] + .12, z[1] - .12, 12)[:, None], np.linspace(-62, 92, 23)[None], .42)
            S.slab(P, N, .2, mail, w=w, grow=False)
            for i in range(splints):
                x = 12 + (i - (splints - 1) / 2) * 156 / splints
                e = .16 * abs(i - (splints - 1) / 2) / splints
                p = patch(S, F, z[0] + .10 + e, z[1] - .06 - e, x, 2.5, .22, m, .66, .6, taper=.8, rows=10, cols=5, w=w)
                p.spots([(.5, .05), (.5, .95)], r=.2, m=BRASS)
        else:
            for x, wd, k in ((-46, 9.0, .5), (62, 9.0, .5), (8, 9.6, .75)):
                p = patch(S, F, z[0] + .05, z[1] - .02, x, wd, .24, m, lambda u, v, k=k: k + .35 * (1 - np.abs(u)) * (k > .6), 1.6, taper=.82, rows=12, cols=9, w=w, top=lambda u: .8 * (1 - u * u))
                p.roll("left", .13), p.roll("right", .13), p.roll("top", .16)
        if knee:
            P, N = F.at(np.linspace(z[1] - .05, z[1] + .72, 8)[:, None] + .12 * np.cos(np.radians(np.linspace(-80, 90, 21) * 1.6))[None] * np.linspace(0, 1, 8)[:, None], np.linspace(-80, 90, 21)[None], np.linspace(.35, 1.3, 8)[:, None])
            q = S.slab(P, N, .6, "quilted #2c3350 size=1.6 shape=diamond", w={n + "Shin": .8, n + "Leg": .2})
            q.border("top", 1.0, .1, m="broadcloth #3a2018", t=.12)
        for zz in (z[0] + .35, z[1] - .45):
            P, N = F.at(np.full(40, zz), np.linspace(-170, 190, 41)[:-1], .95)
            S.add(ribbon(P, N, 1.5, .2, ties, closed=True), w)
            q = F.at(np.array([zz]), np.array([-14.0 * 1]), 1.2)
            S.stamp(ball(.9, ties, 8, (1.2, .8, .6)), q[0], q[1], w=w)
            for d in (-1, 1):
                B = q[0][0] + np.array([[0, 0, 0], [.03, d * .10, -.06], [.01, d * .14, -.24], [-.01, d * .16, -.42]])
                S.add(ribbon(B, np.repeat(q[1], 4, 0), 1.0, .14, ties), w)
    return S.done()


def tosei(o, color="#17110f", lace="#8f1d1a", style="kebiki", dou_="okegawa", mon=None, cloth="cloth pat=wave,#2a3558,#8f9bb8 kind=cotton size=.6", parts="suneate haidate kote dou kusazuri sode", obi="cotton #e4dcc6", plate=None, trim=None, panels=7, wear=.4, **kw):
    """complete Japanese armour of a mounted samurai, 1550-1650. color = lacquer (Takeda red "#7a1a12"), lace = silk; style of the lacing: kebiki, sugake; dou_ = style of the cuirass; parts can be left out. Put it on over narrow sleeves and short trousers. -> {part: Suit}"""
    m, l = "urushi %s wear=%.2f" % (color, wear), "lacing " + lace
    out = {}
    P = parts.split()
    if "suneate" in P:
        out["suneate"] = suneate(o, m, cloth)
    if "haidate" in P:
        out["haidate"] = haidate(o, cloth, m)
    if "kote" in P:
        out["kote"] = kote(o, cloth, m)
    if "dou" in P:
        out["dou"] = dou(o, m, dou_, l, mon, plate=plate, trim=trim, **kw)
    if "kusazuri" in P:
        out["kusazuri"] = kusazuri(o, m, l, style, panels)
    if "sode" in P:
        out["sode"] = sode(o, m, l, style, top=m)
    if obi and "dou" in P:
        o.sash(8.12, 4.5, obi, folds=3, depth=.4)
        o.knot(12, 8.12, 4.5, obi)
    return out


def okashi(o, color="#17110f", mon=("gold wear=.6", "disc", 11), lace="#1d2a4d", panels=6, rows=4, kote_=True, suneate_=True, cloth="cotton #2b3350", obi=None, wear=.6, **kw):
    """lent armour of the ashigaru: plain black okegawa cuirass with the clan mark, few laced lames, simple sleeves and shin splints. -> {part: Suit}"""
    m, l = "urushi %s wear=%.2f rough=.3 coat=.45" % (color, wear), "lacing " + lace
    out = {}
    if suneate_:
        out["suneate"] = suneate(o, m, cloth, splints=5, knee=False)
    if kote_:
        out["kote"] = kote(o, cloth, m, splints=5, upper=False, hand=False)
    out["dou"] = dou(o, m, "okegawa", l, mon, collar=None, rows=4, **kw)
    out["kusazuri"] = kusazuri(o, m, l, "sugake", panels, rows, h=4.8)
    if obi:
        o.sash(8.12, 4, obi, folds=3, depth=.4)
    return out


# ================================================================ Qing
def qing(o, color="#2b4f9e", border="#1a1c22", stud="gold wear=.35", fabric="satin", hem="shin", mirror_=True, sleeves=None, shoulders=True, lining="silk #8a2a22", step_=(6.5, 5.5), pattern=None, label="dingjia", collar=None, gilt="gold wear=.4", apron=True, w=8.1):
    """brigandine of the Eight Banners (dingjia): silk jacket with rows of gilt studs over hidden plates, shoulder guards, two long skirt flaps, groin and side flap, mirror. color = banner, border = colour of the edges (bordered banners: "#b02a22", for red "#e8e2d2");
    sleeves: material of gilt lames on the arms (officers, imperial guard) or None; pattern: cloth pattern text for the silk. -> dict"""
    m = "cloth %s kind=%s" % (color, fabric) if not pattern else pattern
    b = "cloth %s kind=velvet" % border
    know(m), know(b)
    out = {}
    if sleeves:
        out["arms"] = arm_hoops(o, sleeves)
    sk = o.skirt(label + "_flaps", m, fabric="quilt", waist=w, hem=hem, ease=2.4, flare=9, full=(1.0, 1.04), vents=[(0, "waist", 3.0), (180, "waist", 3.0)], thick=.7, box=2.3)
    studs(o, sk, step_, None, .55, stud, margin=3.6, label=label + "_skirt_studs", z=(0, 7.35), h=.55)
    c = vest(o, m, 7.45, label, None, fabric="quilt", thick=.7, flare=1.5, ease=dict(chest=1.8, waist=1.6, hip=2.6), armhole=.5, neck=(7.6, 0))
    studs(o, c, step_, None, .55, stud, margin=2.8, h=.55)
    for g, ed in ((sk, ("hem", "vent0", "vent1")), (c, ("hem", "neck", "armhole"))):
        for e in ed:
            if g.edges(e):
                o.trim(g, e, b, 2.6 if g is sk else 1.8, inset=0)
                o.trim(g, e, gilt, .35, inset=2.9 if g is sk else 2.1)
    out["skirt"], out["jacket"] = sk, c
    S = Suit(o, label + "_guards", trunk_w(o, .5))
    if shoulders:
        for sd in (1, -1):
            n = "L" if sd > 0 else "R"
            F = Form(o, "arm", sd, gap=.6, soft=(5, 24))
            W = {n + "Arm": .6, n + "Shoulder": .4}
            v, u = np.linspace(0, 1, 15), np.linspace(-1, 1, 21)
            hw = table([(0, 34), (.35, 62), (.7, 74), (.92, 60), (1, 40)], v)
            P, N = F.at(-.20 + .47 * v[:, None] + .02 * (1 - u[None] ** 2) * v[:, None], 92 + u[None] * hw[:, None], .15 + .3 * np.sin(np.pi * v)[:, None])
            p = S.slab(P, N, .7, m, w=W, name=n + "shoulder")
            for e in ("top", "left", "right", "bottom"):
                p.border(e, 1.6, .05, m=b, t=.14), p.roll(e, .17, m=gilt)
            p.spots([(x, y) for y in (.30, .48, .66, .84) for x in ((.25, .5, .75) if y < .4 else (.16, .39, .61, .84))], r=.5, m=stud)
            P, N = F.at(np.linspace(-.23, -.12, 5)[:, None], np.linspace(60, 124, 9)[None], .95)   # gilt cap at the neck end
            q = S.slab(P, N, .2, gilt, w=W)
            q.roll("bottom", .2), q.roll("top", .14)
            o_ = S.slab(*F.at(np.linspace(.02, .19, 6)[:, None], np.linspace(-62, -8, 9)[None] + 180 * 0, .2), .5, m, w={n + "Arm": .5, "Ribcage": .5})     # armpit flap in front
            for e in ("top", "bottom", "left", "right"):
                o_.border(e, 1.0, .05, m=b, t=.12)
    if apron:
        F = Form(o, "trunk", gap=.8, soft=(5, 24), lo=4.6)
        for a, wd, z0, z1, k in ((0, 17, 6.15, 7.75, "groin"), (84, 15, 6.35, 7.65, "side")):
            p = patch(S, F, z0, z1, a, wd, .7, m, .2, 1.5, taper=1.18, rows=11, cols=15, name=k, w=hang_w(o, follow=.35), bottom=(lambda u: -2.2 * (1 - abs(u))) if k == "groin" else None)
            for e in ("top", "bottom", "left", "right"):
                p.border(e, 1.7, .05, m=b, t=.14), p.roll(e, .16, m=gilt)
            p.spots([(x, y) for y in (.25, .5, .75) for x in (.28, .5, .72)], r=.5, m=stud)
    S.done()
    out["guards"] = S
    if mirror_:
        out["mirror"] = mirror(o, 6.6, 9.45, back=False, straps=None, rim=gilt, label=label + "_mirror")
    if collar:
        o.collar(c, 4, mat=collar)
    return out


def arm_hoops(o, m="gold wear=.4", t=(.30, .95), n=15, sides=(1, -1), label="arm_hoops", gap=.35, lace=None, w=None):
    """arms covered by narrow overlapping hoops: Qing guards' gilt sleeves, laced arm armour"""
    S = Suit(o, label)
    a = np.linspace(0, 360, 25)[:-1]
    for sd in sides:
        F = Form(o, "arm", sd, gap=gap, soft=(3, 20))
        W = arm_w(o, sd)
        h = (t[1] - t[0]) / n
        for k in range(n):
            P, N = F.at(t[0] + h * (k + np.linspace(0, 1.25, 3))[:, None], a[None], np.array([.0, .16, .34])[:, None])
            p = S.slab(P, N, .14, m, w=S.rigid(P, W), wrap=True)
        p.roll("top", .2)
    return S.done()


# ================================================================ North America, Africa
def _figure_crest(x, y):
    """Northwest coast style mask: ovoid eyes, brows, wide mouth with teeth, cheeks"""
    X = np.abs(x)
    e = lambda cx, cy, rx, ry, p=2.6: (np.abs((X - cx) / rx) ** p + np.abs((y - cy) / ry) ** p) ** (1 / p) - 1
    eye = np.maximum(e(.42, .28, .34, .22) * .25, -(e(.42, .28, .24, .14)) * .2)
    pup = e(.42, .28, .12, .09) * .1
    brow = np.maximum(e(.44, .62, .44, .20) * .2, -(e(.44, .50, .44, .16)) * .2)
    lips = np.maximum(e(0, -.48, .74, .30, 3) * .3, -(e(0, -.48, .60, .15, 3)) * .2)
    teeth = np.maximum(np.maximum(np.abs(y + .48) - .14, X - .56), .035 - np.abs((X * 5.0) % 1 - .5) * .2)
    nose = np.maximum(np.abs(y + .02) - .12, np.abs(X - .16) - .09)
    cheek = np.maximum(e(.80, -.05, .17, .36) * .2, -(e(.80, -.05, .08, .22)) * .1)
    return np.minimum.reduce([eye, pup, brow, lips, teeth, nose, cheek])


FIGURES["crest"] = _figure_crest


def slats(o, m="wood #8a6a48 wear=.5 dirt=.4", cord="rope #cdbb95", hem=6.35, top=10.2, slat=2.6, rods=True, bands=4, paint=(("paint #1c1b1a wear=.55", "crest", 25), ), collar=False, label="slats", tie="leather #6a4a30", gap=.7, w=None, coins=0):
    """Tlingit armour of wooden slats and rods, woven together with sinew: breast and back piece, longer in the middle, painted crest. coins = number of Chinese coins sewn on. -> Suit"""
    S = Suit(o, label, w or trunk_w(o, .45, 7.4, 10))
    F = S.forms["trunk"] = Form(o, "trunk", gap=gap, soft=(6, 26), lo=5.0, shape=lambda z, a, R: R + np.clip(7.4 - z, 0, 3) * .10)
    zb = Z(hem)
    hw = hang_w(o, follow=.35)
    for name, mid in (("front", 0), ("back", 180)):
        R = float(F.radius(np.array(8.6), np.array(float(mid))))
        n = int(round(math.radians(150) * R * 1.1 / (slat * CM)))
        A = np.linspace(-78, 78, n)
        hi = np.where(np.abs(A) < 44, top + (.12 if mid else 0), np.interp(np.abs(A), [44, 52, 62, 90], [9.7, 9.25, 9.05, 9.0]))
        lo = zb + .55 * (np.abs(A) / 78) ** 2.0
        rod = np.array([rods and i % 4 == 2 for i in range(n)])
        zz = np.linspace(0, 1, 11)
        for i in range(n):
            s = lo[i] + (hi[i] - lo[i]) * zz
            wd = slat * (.93 if not rod[i] else .42)
            P, N = F.at(s, np.full(11, mid + A[i]), .1)
            T = np.gradient(P, axis=0)
            X = unit(np.cross(T, N))
            if rod[i]:
                S.add(tube(P + N * .45 * CM, .48 * CM, 7, m))
            else:
                u = np.linspace(-1, 1, 4)
                Q = P[:, None] + X[:, None] * (u[None, :, None] * wd / 2 * CM) + N[:, None] * (.22 * (1 - u ** 2) * CM)[None, :, None]
                S.slab(Q if True else Q, np.repeat(N[:, None], 4, 1), .5, m, soft=.45, grow=False)
        zc = np.linspace(lo.max() + .12, 8.95, bands - 1).tolist() + [9.75]
        for b, z0 in enumerate(zc):
            ok = hi > z0 + .12
            Ab = A[ok]
            f = np.interp(np.arange(0, len(Ab) - .4, .5), np.arange(len(Ab)), Ab)
            for r in range(5 if b < len(zc) - 1 else 4):
                sgn = np.where(np.arange(len(f)) % 2 == 0, 1, 0)
                alt = (np.arange(len(f)) // 2 + r) % 2
                l = np.where(sgn, np.where(alt, .86, .12), .42)
                P, N = F.at(np.full(len(f), z0 + (r - 2) * .55 * CM), mid + f, l)
                S.add(tube(P, .23 * CM, 5, cord))
        S.plates[name] = Plate(S, *F.at(np.linspace(zb, top, 24)[:, None], mid + np.linspace(-46, 46, 21)[None], .6), 0, S.w, False, m)
        g = grid(S.plates[name].P)
        P, N = F.at(np.linspace(zb + .3, 9.0, 16)[:, None], mid + np.linspace(-80, 80, 27)[None], .7)
        for Q, M in ((P, N), F.at(np.linspace(9.0, top, 8)[:, None], mid + np.linspace(-44, 44, 13)[None], .7)):
            g = grid(Q)
            S.outer.append(S.weigh(g if (g.normals() * M.reshape(-1, 3)).sum() > 0 else g.flip()))
    for pm, fig, size in paint or ():
        S.add(emblem(F, FIGURES.get(fig, fig), 8.75, 0, size, .74, .02, pm, 90))
    if coins:
        rng = np.random.default_rng(2)
        q = grid(np.stack([np.concatenate([ring(16, r), np.full((16, 1), z)], 1) for r, z in ((1.25, 0), (1.25, .14), (1.05, .15), (1.0, .10), (.35, .10), (.33, .0))]), wrap=True, mat="oldbronze")
        q = q if q.normals()[40, 2] > 0 else q.flip()
        a, z = rng.uniform(-60, 60, coins), rng.uniform(zb + .5, 8.9, coins)
        P, N = F.at(z, a, .72)
        S.stamp(q, P, N)
    S.done()
    for sg in (1, -1):
        a, b = S.plates["front"], S.plates["back"]
        o.lay([b.at(.5 - sg * .36, .97, .2)[0], o.core.near([[.02, .80 * sg, 11.2]])[0][0], a.at(.5 + sg * .36, .97, .2)[0]], 4.4, tie, thick=.4, lift=.1, label=label + "_ties", tight=12)
    G = Suit(o, label + "_ties", S.w)
    for sg in (1, -1):
        for z in (7.4, 8.1, 8.75):
            _strap(G, F, z, sg * 72, z, sg * 108, 1.6, tie, .75, buckle_=None)
    G.done(False, False)
    if collar:
        gorget(o, m, front=1.25, lames=1, rivet=cord, label=label + "_collar", t=.5)
    return S


LIFIDA = dict(kano="#b3262a,#e8dfc8,#24408a,#e0ab2f", sokoto="#a8242a,#eadfc4,#1c2a52,#d9a02c,#2f5e3a", bornu="#1f1e1c,#e6dcc4,#9e2a22", mamprusi="#e6dcc2,#26314f,#8f2f24", plain=None)


def lifida(o, colors="sokoto", hem="calf", tile_=11, size=3.6, thick=2.0, sleeve=.92, collar=6, base="#d8cdb0", binding="#7a1f1c", label="lifida", shape="diamond", front=False, flare=14, **kw):
    """kapok-quilted armour of the heavy riders of Sokoto, Bornu, Mamprusi, in bold patches. colors: a name from LIFIDA, "#a,#b,#c" or None for one colour. The horse: lifida_horse(). -> Cloth"""
    col = LIFIDA.get(colors, colors)
    m = "quilted %s size=%.1f shape=%s%s" % (base, size, shape, " colors=%s tile_=%.1f" % (col, tile_) if col else "")
    know(m)
    c = o.top(label, m, fabric="quilt", hem=hem, sleeve=sleeve, ease=dict(chest=3.5, waist=4.5, hip=5.5), straight=.8, flare=flare, arm=(4.5, 4.5, 4.5), full=(1.03, 1.05, 1.08), neck=(8.8, 0), thick=thick, vents=((0, "hip", 2.5), (180, "hip", 2.5)) if Z(hem) < 5.5 else (), front=[("neck", .05), ("hip", .05)] if front else None, **kw)
    b = "cloth %s kind=cotton" % binding
    know(b)
    for e in ("hem", "cuff", "neck", "vent0", "vent1"):
        if e in c.cuts and c.edges(e):
            o.trim(c, e, b, 2.0, inset=0)
    if collar:
        o.collar(c, collar, mat=m, thick=thick * .8, lean=-.03)
    return c


def mail_collar(o, m=MAIL, reach=1.55, front=1.6, label="mail_collar", w=None, teeth=0.0, clasp=BRASS):
    """mail cape over neck and shoulders ("bishop's mantle"), also below a gorget; teeth: cm of points at the lower edge"""
    S = Suit(o, label, w or (lambda V: o_weights(o, V)))
    know(m)
    Y = Yoke(o, gap=.2, soft=(1.6, 10))
    a = np.linspace(-180, 180, 73)[:-1]
    out = reach + (front - reach) * np.clip(np.cos(np.radians(a)), 0, 1) ** 2 + teeth * CM * (np.abs((a / 10.0) % 1 - .5) * 2 - .5)
    v = np.linspace(0, 1, 12)[:, None]
    P, N = Y.at(np.minimum(out, 1.72)[None] + (.56 - np.minimum(out, 1.72)[None]) * v, a[None], .1)
    S.slab(P, N, .35, m, wrap=True)
    return S.done()
