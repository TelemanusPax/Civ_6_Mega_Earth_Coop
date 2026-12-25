"""Cloth that hangs, folds and rubs on a body. A garment starts as a shell round the body; where the tailor gave more cloth than the shell has room for, it folds.
  c = Cloth(X, Q)                     a quad mesh in cm
  c.full(axis, along, across)         how much longer the cloth is than the shell (1 = as it is), along an axis per point and across it
  c.wool(weight, bend, stretch)       material: grams per square metre, bending stiffness, both physical
  Y = c.fall(field, gap, ...)         lets it fall; field: craft.Dist of what is underneath, gap: least distance (cm) of every point"""
import numpy as np
import craft
from geo import unit


class Net:
    """edges, diagonals and grid lines of a quad mesh"""

    def __init__(s, Q, n):
        s.Q, s.n = np.asarray(Q, int), n
        Q = s.Q
        a, b = Q, np.roll(Q, -1, 1)
        e = np.stack([np.minimum(a, b), np.maximum(a, b)], -1).reshape(-1, 2)
        k, inv, cnt = np.unique(e[:, 0].astype(np.int64) * n + e[:, 1], return_inverse=True, return_counts=True)
        s.E = np.stack([k // n, k % n], 1)
        s.rim = s.E[cnt == 1]
        s.D = np.concatenate([Q[:, [0, 2]], Q[:, [1, 3]]])
        # opposite neighbours at every point
        v, p, q = Q.ravel(), np.roll(Q, 1, 1).ravel(), np.roll(Q, -1, 1).ravel()
        o = np.argsort(v, kind="stable")
        v, p, q = v[o], p[o], q[o]
        val = np.bincount(v, minlength=n)
        start = np.concatenate([[0], np.cumsum(val)])
        edge = np.zeros(n, bool)
        edge[s.rim.ravel()] = True
        s.edge, s.val = edge, val
        r = np.nonzero((val == 4) & ~edge)[0]
        P, N = p[start[r][:, None] + np.arange(4)], q[start[r][:, None] + np.arange(4)]
        g = lambda x: np.take_along_axis(N, np.argmax(P == x[:, None], 1)[:, None], 1)[:, 0]
        x = g(N[:, 0])
        y = g(x)
        T = [np.stack([P[:, 0], r, x], 1), np.stack([N[:, 0], r, y], 1)]
        w = [np.ones(len(r)), np.ones(len(r))]
        for i in np.nonzero((val != 4) & (val > 0) & ~edge)[0]:                      # poles: every neighbour with those across
            P1, N1 = p[start[i]:start[i + 1]], q[start[i]:start[i + 1]]
            nx = dict(zip(P1, N1))
            c = [P1[0]]
            while len(c) < len(P1):
                c.append(nx[c[-1]])
            k = len(c)
            j = max(1, k // 2)
            for a_ in range(k):
                T.append(np.array([[c[a_], i, c[(a_ + j) % k]]]))
                w.append(np.array([2.0 / k]))
        # lines along the border
        if len(s.rim):
            m = {}
            for a_, b_ in s.rim:
                m.setdefault(a_, []).append(b_)
                m.setdefault(b_, []).append(a_)
            t = [(x[0], i, x[1]) for i, x in m.items() if len(x) == 2]
            T.append(np.array(t))
            w.append(np.full(len(t), 2.0))
        # border points still bend across the border's direction: their line inwards has no partner, nothing to do
        s.T, s.Tw = np.concatenate(T), np.concatenate(w)


def areas(X, Q):
    a = np.linalg.norm(np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]), axis=1) / 2
    return np.bincount(Q.ravel(), np.repeat(a / 4, 4), len(X))


class Cloth:
    def __init__(s, X, Q, net=None):
        s.X, s.Q = np.asarray(X, float), np.asarray(Q, int)
        s.net = net or Net(Q, len(X))
        n = s.net
        s.L = np.linalg.norm(s.X[n.E[:, 1]] - s.X[n.E[:, 0]], axis=1)
        s.Ld = np.linalg.norm(s.X[n.D[:, 1]] - s.X[n.D[:, 0]], axis=1)
        s.A = areas(s.X, s.Q)
        s.fe, s.fd = np.ones(len(n.E)), np.ones(len(n.D))
        s.wool()

    def full(s, axis, along=1.0, across=1.0):
        """axis: direction per point (or one direction); along, across: numbers per point or one number"""
        N = len(s.X)
        ax = np.broadcast_to(np.asarray(axis, float), (N, 3))
        al, ac = np.broadcast_to(np.asarray(along, float), (N,)), np.broadcast_to(np.asarray(across, float), (N,))
        for E, f in ((s.net.E, s.fe), (s.net.D, s.fd)):
            d = unit(s.X[E[:, 1]] - s.X[E[:, 0]])
            a = unit(ax[E[:, 0]] + ax[E[:, 1]])
            c2 = (d * a).sum(1) ** 2
            f *= np.sqrt((al[E].mean(1)) ** 2 * c2 + (ac[E].mean(1)) ** 2 * (1 - c2))
        return s

    def scale(s, f):
        """rest lengths times f, per point"""
        for E, g in ((s.net.E, s.fe), (s.net.D, s.fd)):
            g *= np.asarray(f)[E].mean(1)
        return s

    def wool(s, weight=420, bend=900.0, stretch=4e5, shear=2.5e4):
        """weight g/m2; bend dyn cm (linen 80, uniform wool 900, thick coat 2500, leather 6000), also per point; stretch and shear dyn/cm"""
        s.weight, s.bend, s.stretch, s.shear = weight, bend, stretch, shear
        return s

    def fall(s, field, gap=.4, most=1e3, pull=.0, goal=None, hold=0.0, start=None, steps=1200, ramp=500, mu=.45, self_=None, fixed=None, dt=1 / 900, damp=.006, grav=(0, 0, -981), noise=.02, seed=1, say=False):
        n, N = s.net, len(s.X)
        m = np.maximum(s.A, 1e-4) * s.weight * 1e-4
        W = 1 / m
        if fixed is not None:
            W = np.where(fixed, 0, W)
        X = np.array(s.X if start is None else start, float)
        X = X + np.random.default_rng(seed).normal(size=X.shape) * noise
        D = np.concatenate([n.E, n.D])
        La = np.concatenate([np.linalg.norm(X[n.E[:, 1]] - X[n.E[:, 0]], axis=1), np.linalg.norm(X[n.D[:, 1]] - X[n.D[:, 0]], axis=1)])
        Lb = np.concatenate([s.L * s.fe, s.Ld * s.fd])
        st = np.broadcast_to(np.asarray(s.stretch, float), (N,))
        sh = np.broadcast_to(np.asarray(s.shear, float), (N,))
        Dk = np.concatenate([1 / st[n.E].mean(1), 1 / sh[n.D].mean(1)])
        T = n.T
        h1, h2 = [np.maximum(np.linalg.norm(s.X[T[:, i]] - s.X[T[:, 1]], axis=1), 1e-3) for i in (0, 2)]
        Bw = np.stack([2 / (h1 * (h1 + h2)), 2 / (h2 * (h1 + h2))], 1)
        be = np.broadcast_to(np.asarray(s.bend, float), (N,))
        Bk = 1 / np.maximum(be[T[:, 1]] * n.Tw * s.A[T[:, 1]], 1e-6)
        Y, r = craft.drape(X, W, s.X, D, La, Lb, Dk, T, Bw, Bk, s.X if goal is None else goal, hold, field, gap, most, pull, mu, self_=self_ if self_ is not None else .75 * float(np.median(s.L)), steps=steps, ramp=ramp, dt=dt, damp=damp, grav=grav)
        if say:
            l = np.linalg.norm(Y[n.E[:, 1]] - Y[n.E[:, 0]], axis=1) / Lb[:len(n.E)]
            print("  cloth %d points, %d steps: speed %.2f (most %.1f) cm/s, stretch %.3f..%.3f (1%%..99%%)" % (N, steps, r[0], r[1], *np.percentile(l, [1, 99])))
            if r[1] > 400 or not np.isfinite(Y).all():
                print("  !! TORN: %d points still fly about, the fastest at (%.1f, %.1f, %.1f); look for a ledge, a slit or a wrong sign in what the cloth falls on" % (r[3], *Y[int(r[2])]))
        return Y
