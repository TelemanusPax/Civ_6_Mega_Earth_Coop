"""The finished body: mesh, distance field and smooth bone weights, and how other parts (clothes, belts, armour) get their weights from it.
b = Body(build=dict(muscle=.7), face=dict(...)); b.part (nude skin with weights), b.near(points), b.wear(part) gives a part the weights of the skin below."""
import hashlib, os, pickle
import numpy as np
from mathutils.kdtree import KDTree
from .core import Part, CM
from . import human, head as head_
from .sdf import mesh_of, smin
from .figure import OUT
VERSION = 6


def cached(kind, key, make):
    """keeps the result of make() on disk; key: anything with a stable repr"""
    f = os.path.join(OUT, "cache", kind, hashlib.md5(repr((VERSION, key)).encode()).hexdigest()[:20] + ".pkl")
    if os.path.exists(f):
        try:
            return pickle.load(open(f, "rb"))
        except (EOFError, pickle.UnpicklingError):
            pass
    r = make()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    t = f + ".%d" % os.getpid()
    pickle.dump(r, open(t, "wb"), protocol=4)
    os.replace(t, f)
    return r


def neighbours(p):
    """edges of a mesh as (starts, neighbours) lists, for quick smoothing"""
    nx = p.lv.copy()
    nx[:-1] = p.lv[1:]
    nx[p.fs[1:] - 1] = p.lv[p.fs[:-1]]
    e = np.unique(np.sort(np.stack([p.lv, nx], 1), 1), axis=0)
    a, b = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    o = np.argsort(a, kind="stable")
    a, b = a[o], b[o]
    lone = np.setdiff1d(np.arange(len(p.v)), a)
    a, b = np.concatenate([a, lone]), np.concatenate([b, lone])
    o = np.argsort(a, kind="stable")
    a, b = a[o], b[o]
    return np.concatenate([[0], np.nonzero(np.diff(a))[0] + 1]), b


def spread(nb, W, n, keep=.5):
    """n rounds of averaging with the neighbours"""
    st, b = nb
    c = np.diff(np.concatenate([st, [len(b)]]))[:, None]
    W = np.asarray(W, np.float32)
    flat = W.ndim == 1
    if flat:
        W = W[:, None]
    for _ in range(n):
        W = keep * W + (1 - keep) * np.add.reduceat(W[b], st, axis=0) / c
    return W[:, 0] if flat else W


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def zones(P, J):
    """hard bone zones of the left half (y mirrored): group (0 trunk, 1 arm, 2 leg) and part number in the group"""
    Q = P * (1, 0, 1) + np.abs(P) * (0, 1, 0)
    Y = lambda n: np.array([J[n][0], abs(J[n][1]), J[n][2]])
    S, E, H, K, A, T = Y("LArm"), Y("LForearm"), Y("LHand"), Y("LShin"), Y("LFoot"), Y("LToe1")
    x, y, z = Q.T
    d1, d2 = (E - S) / np.linalg.norm(E - S), (H - E) / np.linalg.norm(H - E)
    far = np.minimum(np.linalg.norm(np.cross(Q - S, d1), axis=1), np.linalg.norm(np.cross(Q - E, d2), axis=1))
    arm = ((y - 1.12) * .957 - (z - 9.70) * .291 - .50 * np.clip(z - 9.55, 0, 1) > 0) & ((far < 1.0) | (y > 2.0)) & (z < 11.3)       # the top of the shoulder stays with the trunk when the arm sinks
    crease = np.where(x > .25, 6.0 + .92 * y, 5.95 + .55 * y)
    leg = ~arm & (z < crease)
    g = np.where(arm, 1, np.where(leg, 2, 0))
    k = np.zeros(len(Q), int)
    tr = z - .22 * (.3 - x)
    t = np.select([z > 11.55 + .30 * (.45 - x), z > 10.92 + .22 * (.2 - x), (z > 10.22) & (y > .72), z > 8.55, z > 7.55], [5, 4, 3, 2, 1], 0)       # Head Neck Shoulder Ribcage Spine1 Pelvis
    ne = d1 + d2
    f = (Q - E) @ d2 / np.linalg.norm(H - E)
    a = np.where((Q - E) @ ne < 0, 0, np.select([f < .30, f < .68, f < 1.0], [1, 2, 3], 4))                                                # Arm Forearm Twist01 Twist02 Hand
    ft = (T - A) * (1, 1, 0)
    ft /= np.linalg.norm(ft)
    l = np.where(z > K[2], 0, np.where((z > A[2] - .1) | ((Q - A) @ ft < -.02) & (z > A[2] - .35), 1, np.where((Q - T) @ ft > 0, 3, 2)))      # Leg Shin Foot Toe
    return g, np.where(g == 0, t, np.where(g == 1, a, l))


TRUNK = ("Pelvis", "Spine1", "Ribcage", "Shoulder", "Neck", "Head")
ARM = ("Arm", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand")
LEG = ("Leg", "Shin", "Foot", "Toe1")


def weigh(p, J=None, wide=150, fine=55):
    """smooth weights for a skin mesh of about .06 spacing"""
    J = J or human.J0
    nb = neighbours(p)
    g, k = zones(p.v, J)
    left = p.v[:, 1] >= 0
    G = np.stack([g == 0, (g == 1) & left, (g == 1) & ~left, (g == 2) & left, (g == 2) & ~left], 1)
    G = spread(nb, G, wide)
    out = {}
    tk = np.where((k == 3) & (g == 0), np.where(left, 3, 6), k)
    T = spread(nb, np.stack([(tk == i) & (g == 0) for i in range(7)], 1), wide // 2)
    T /= np.maximum(T.sum(1, keepdims=True), 1e-6)
    near = np.zeros((len(p.v), 7), bool)
    for i, n in enumerate(("Pelvis", "Spine1", "Ribcage", "LShoulder", "Neck", "Head", "RShoulder")):
        out[n] = G[:, 0] * T[:, i]
    for names, gi, c in ((ARM, 1, (1, 2)), (LEG, 2, (3, 4))):
        L = spread(nb, np.stack([(k == i) & (g == gi) for i in range(len(names))], 1), fine)
        first = np.zeros(len(names))
        first[0] = 1
        s = L.sum(1, keepdims=True)
        L = np.where(s > 1e-4, L / np.maximum(s, 1e-4), first)
        for side, col in zip("LR", c):
            for i, n in enumerate(names):
                out[side + n] = G[:, col] * L[:, i]
    miss = 1 - sum(out.values())
    out["Pelvis"] = out["Pelvis"] + np.where(p.v[:, 2] < 8, miss, 0)
    out["Ribcage"] = out["Ribcage"] + np.where(p.v[:, 2] >= 8, miss, 0)
    return {n: x.astype(np.float32) for n, x in out.items() if x.max() > .004}


# usual men and women; using these names keeps the cloth cache useful
MEN = dict(average=dict(), lean=dict(muscle=.38, fat=.05, waist=.95), wiry=dict(muscle=.6, fat=.0, waist=.92, arm=.95), strong=dict(muscle=.85, fat=.15, chest=1.05, shoulder=1.03), heavy=dict(muscle=.6, fat=.8, belly=.6, waist=1.1),
           old=dict(muscle=.3, fat=.35, belly=.25, shoulder=.97), boy=dict(muscle=.25, fat=.1, shoulder=.93, chest=.94, arm=.92, leg=.94), woman=dict(female=1.0, muscle=.35, fat=.3))


STANDARD = dict(muscle=.6, fat=.08, waist=.95)                  # the one body of all men: every garment is cut and tested on it, and the cloth cache serves all civilizations


class Body:
    """build: a name from MEN or a dict, see human.BUILD; face: see head.FACE (for the neck); J: joints when bones were moved"""

    def __init__(self, build=None, face=None, J=None, feet=True, h=.06):
        self.build, self.face, self.J = dict(MEN[build] if isinstance(build, str) else build or {}), dict(face or {}), J or human.J0
        neck = {k: self.face[k] for k in ("neck", "female", "width", "length", "jaw_w") if k in self.face}
        self.key = (sorted(self.build.items()), sorted(neck.items()), sorted((k, tuple(np.round(v, 3))) for k, v in self.J.items()) if J else None, feet, h)
        self.sculpt = human.body(self.build, self.J, feet)
        hd = head_.head({**self.face, "mouth_open": 0})
        inner, H = self.sculpt, hd

        def field(P):
            d = inner(P)
            m = P[:, 2] > 10.6
            if m.any():
                Q = P[m]
                fade = .45 * step(Q[:, 2], 10.95, 11.35)
                d[m] = smin(d[m] + fade, H(head_.unplace(Q)) * CM, .10)
            return d
        def throat(P):
            """like field, but the head ends below the jaw: for clothes, which must not grow round the chin"""
            d = inner(P)
            m = P[:, 2] > 10.6
            if m.any():
                Q = P[m]
                fade = .45 * step(Q[:, 2], 10.95, 11.35)
                jaw = np.maximum((Q[:, 0] - .85) * .66 + (Q[:, 2] - 11.22) * .75, Q[:, 2] - 11.12)
                d[m] = smin(d[m] + fade, np.maximum(H(head_.unplace(Q)) * CM, jaw), .10)
            return d
        self.field, self.throat = field, throat
        self.h, self._tree = h, None
        self.part = cached("body", self.key, self._make).copy()
        self._arms = cached("arms", self.key, self._armgrid)

    def _make(self):
        p = mesh_of(self.throat, self.h, (-1.6, -5.2, -.05), (2.6, 5.2, 11.16), "skin #b98463")          # ends inside the neck of the head: no second jaw under the first
        p.w = weigh(p, self.J)
        return p

    def _armgrid(self, s=.16):
        """how much of the skin nearest to a place belongs to an arm, on a grid (left half)"""
        lo, n = np.array([-3.0, 0, 4.0]), (44, 40, 50)
        G = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) * s + lo
        w = sum(x for k, x in self.part.w.items() if k[1:] in ARM)
        return lo, s, w[self.near(G)].reshape(n).astype(np.float32)

    def arm(self, P):
        """0 trunk .. 1 arm, for places on or round the body"""
        lo, s, g = self._arms
        q = (np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1) - lo) / s
        q = np.clip(q, 0, np.array(g.shape) - 1.001)
        i = q.astype(int)
        f = q - i
        out = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    out = out + g[i[:, 0] + a, i[:, 1] + b, i[:, 2] + c] * np.abs(1 - a - f[:, 0]) * np.abs(1 - b - f[:, 1]) * np.abs(1 - c - f[:, 2])
        return out

    @property
    def tree(self):
        if self._tree is None:
            t = KDTree(len(self.part.v))
            for i, c in enumerate(self.part.v):
                t.insert(c, i)
            t.balance()
            self._tree = t
        return self._tree

    def near(self, P):
        """number of the nearest skin point for every point"""
        f = self.tree.find
        return np.array([f(q)[1] for q in np.asarray(P, float)], int)

    def wear(self, part, smooth=4, at=None, only=None):
        """the part gets the weights of the skin below it, smoothed. at: other places to look from (e.g. the part before it was draped);
        only: names of bones that count"""
        p = part.copy()
        ix = self.near(part.v if at is None else at)
        W = {k: x[ix] for k, x in self.part.w.items() if only is None or k in only}
        n = list(W)
        M = np.stack([W[k] for k in n], 1)
        s = M.sum(1, keepdims=True)
        M = np.where(s > 1e-3, M / np.maximum(s, 1e-3), 0)
        if smooth:
            M = spread(neighbours(p), M, smooth)
        M /= np.maximum(M.sum(1, keepdims=True), 1e-6)
        p.w = {k: M[:, i] for i, k in enumerate(n) if M[:, i].max() > .004}
        return p
